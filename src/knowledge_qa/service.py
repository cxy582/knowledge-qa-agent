"""服务层：串联导入、索引、问答，供 CLI 与 Web 界面共用。"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from llama_index.core import Document, Settings, VectorStoreIndex

from .agent import build_agent
from .config import settings
from .indexing import KnowledgeIndex
from .ingestion import ingest
from .models import configure_models

logger = logging.getLogger(__name__)


@dataclass
class AnswerResult:
    """一次问答的完整结果。"""

    status: str
    answer: str
    citations: list[dict]
    message: str = ""
    # 检索过程可视化数据（Web 界面使用，CLI 忽略）
    debug: dict = field(default_factory=dict)
    elapsed_ms: int = 0
    # 答案来源：knowledge_base / web / none，前端据此标注来源
    source: str = "knowledge_base"


class KnowledgeService:
    """对外提供 import / ask 两个高层操作。"""

    def __init__(self) -> None:
        settings.ensure_dirs()
        configure_models(settings)
        self.index_manager = KnowledgeIndex(settings)
        self._index: VectorStoreIndex | None = None
        self._graph = None

    @property
    def index(self) -> VectorStoreIndex | None:
        if self._index is None:
            self._index = self.index_manager.load()
        return self._index

    def import_sources(
        self,
        paths: list[Path | str] | None = None,
        urls: list[str] | None = None,
        notes_folder: Path | str | None = None,
        rebuild: bool = False,
    ) -> int:
        """导入资料并更新索引，返回导入的文档块数。"""
        documents: list[Document] = ingest(paths=paths, urls=urls, notes_folder=notes_folder)
        return self._add_documents(documents, rebuild)

    def _add_documents(self, documents: list[Document], rebuild: bool = False) -> int:
        """把文档写入索引；所有导入通道共用，保证索引与 Agent 图同步刷新。"""
        if not documents:
            return 0
        if rebuild or self.index is None:
            self._index = self.index_manager.build(documents)
        else:
            self._index = self.index_manager.add(documents)
        self._graph = None  # 索引变化，重建图
        return len(documents)

    def import_media(
        self,
        paths: list[Path | str] | None = None,
        urls: list[str] | None = None,
        model_size: str | None = None,
        language: str | None = None,
        rebuild: bool = False,
    ) -> dict:
        """把本地视频/音频或视频链接转写成带时间戳的文档并入库。"""
        from .ingestion.media import fetch_url, media_to_documents

        model_size = model_size or settings.asr_model_size
        if language is None:
            language = settings.asr_language
        documents: list[Document] = []
        details: list[dict] = []
        for raw in paths or []:
            path = Path(raw)
            if not path.is_file():
                raise FileNotFoundError(f"媒体文件不存在：{path}")
            docs, info = media_to_documents(
                path, model_size=model_size, language=language
            )
            documents.extend(docs)
            details.append({"name": path.name, **info})

        for url in urls or []:
            path, _ = fetch_url(url)
            docs, info = media_to_documents(
                path, model_size=model_size, language=language,
                display_name=urlparse(url).path.rsplit("/", 1)[-1] or url[:48],
                source_url=url,
            )
            documents.extend(docs)
            details.append({"name": url[:60], **info})

        return {
            "imported": self._add_documents(documents, rebuild),
            "segments": sum(d.get("segments", 0) for d in details),
            "duration": round(sum(d.get("duration", 0) for d in details), 2),
            "details": details,
        }

    def import_transcript(
        self,
        name: str,
        segments: list[dict] | None = None,
        text: str | None = None,
        source_url: str | None = None,
        media_path: str | None = None,
        duration: float | None = None,
        language: str | None = "zh",
        rebuild: bool = False,
    ) -> dict:
        """注入外部转写稿（例如 WorkBuddy 的音频转写结果），享受同一套时间戳检索。"""
        from .ingestion.media import (
            AUDIO_EXTS,
            parse_timestamped_text,
            segments_to_documents,
            probe_duration,
        )

        if not segments:
            segments = parse_timestamped_text(text or "", duration)
        path = Path(media_path) if media_path and Path(media_path).is_file() else None
        documents, info = segments_to_documents(
            segments,
            name=name or "转写稿",
            source_type=(
                "audio" if path and path.suffix.lower() in AUDIO_EXTS
                else "video" if path else "text"
            ),
            source_path=str(path or source_url or ""),
            source_url=source_url,
            media_path=path,
            duration=duration or (probe_duration(path) if path else None),
            language=language,
        )
        return {"imported": self._add_documents(documents, rebuild), **info}

    def rename_source(self, old_name: str, new_name: str) -> dict:
        """重命名一篇文档（修改其所有片段的 source_name 并持久化）。

        文档名存放在每个节点的 metadata["source_name"]，因此要改该来源下的
        全部节点；向量本身由文本内容决定，不受名称影响，无需重新计算。
        """
        old_name = str(old_name or "").strip()
        new_name = str(new_name or "").strip()
        if not old_name:
            raise ValueError("原文档名不能为空")
        if not new_name:
            raise ValueError("新文档名不能为空")
        if new_name == old_name:
            return {"renamed": 0, "old_name": old_name, "new_name": new_name}
        if len(new_name) > 200:
            raise ValueError("文档名过长（最多 200 字）")

        if self.index is None:
            raise ValueError("知识库为空，没有可重命名的文档")

        # LlamaIndex 的 docstore.docs 每次访问都从 kvstore 反序列化出新对象，
        # 直接改节点不会写回。必须操作底层 JSON 再 put_all，才能持久化。
        docstore = self.index.docstore
        collection = docstore._node_collection
        kv = docstore._kvstore
        records = kv.get_all(collection=collection)
        names = [
            str((rec.get("__data__", {}).get("metadata") or {}).get("source_name", ""))
            for rec in records.values()
        ]
        matched = [name == old_name for name in names]
        if not any(matched):
            raise FileNotFoundError(f"知识库中没有文档：{old_name}")
        if new_name in {name for name in names if name != old_name}:
            raise ValueError(f"已存在同名文档：{new_name}")

        changed = 0
        for key, rec in records.items():
            if str((rec.get("__data__", {}).get("metadata") or {}).get("source_name", "")) != old_name:
                continue
            meta = dict(rec["__data__"].get("metadata") or {})
            meta["source_name"] = new_name
            rec["__data__"]["metadata"] = meta
            changed += 1
        kv.put_all(list(records.items()), collection=collection)

        self.index_manager._persist(self.index)
        self._graph = None  # 引用里带来源名，重建图以刷新
        logger.info("文档重命名：%s → %s（%d 个片段）", old_name, new_name, changed)
        return {"renamed": changed, "old_name": old_name, "new_name": new_name}

    def stats(self) -> dict:
        """知识库统计信息，供 Web 界面概览卡片使用。"""
        base = {
            "threshold": settings.similarity_threshold,
            "model": settings.deepseek_model,
            "embed_model": settings.embed_model_name,
        }
        if self.index is None:
            return {
                **base,
                "ready": False,
                "doc_count": 0,
                "chunk_count": 0,
                "sources": [],
                "by_type": {},
            }

        nodes = list(self.index.docstore.docs.values())
        sources: dict[str, dict] = {}
        for node in nodes:
            meta = node.metadata or {}
            name = str(meta.get("source_name", "未知来源"))
            entry = sources.setdefault(
                name,
                {
                    "name": name,
                    "type": str(meta.get("source_type", "unknown")),
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1

        by_type: dict[str, int] = {}
        for entry in sources.values():
            by_type[entry["type"]] = by_type.get(entry["type"], 0) + 1

        return {
            **base,
            "ready": True,
            "doc_count": len(sources),
            "chunk_count": len(nodes),
            "sources": sorted(sources.values(), key=lambda e: -e["chunks"]),
            "by_type": by_type,
        }

    def document(self, name: str) -> dict:
        """按来源名称取回某篇文档的内容，供界面独立窗口查看。

        优先读取本地原始文本（Markdown / TXT 等）；读不到时按索引片段还原，
        并保留片段编号与页码，方便对照检索证据。
        """
        if self.index is None:
            return {"found": False}

        nodes = [
            node
            for node in self.index.docstore.docs.values()
            if str((node.metadata or {}).get("source_name", "")) == name
        ]
        if not nodes:
            return {"found": False}

        meta0 = nodes[0].metadata or {}
        source_path = str(meta0.get("source_path") or "")
        chunks = []
        for i, node in enumerate(nodes, start=1):
            meta = node.metadata or {}
            chunks.append(
                {
                    "index": i,
                    "page_label": (
                        str(meta["page_label"]) if meta.get("page_label") else None
                    ),
                    "timestamp": str(meta["timestamp"]) if meta.get("timestamp") else None,
                    "start_time": float(meta["start_time"]) if meta.get("start_time") is not None else None,
                    "text": node.get_content(metadata_mode="none"),
                }
            )

        raw_text: str | None = None
        if source_path:
            path = Path(source_path)
            text_exts = {".md", ".markdown", ".txt", ".csv", ".json", ".yaml", ".yml"}
            try:
                if (
                    path.is_file()
                    and path.suffix.lower() in text_exts
                    and path.stat().st_size < 2_000_000
                ):
                    raw_text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                raw_text = None

        return {
            "found": True,
            "name": name,
            "type": str(meta0.get("source_type", "unknown")),
            "source_path": source_path,
            "chunk_count": len(nodes),
            "chunks": chunks,
            "raw_text": raw_text,
            "duration": float(meta0["duration"]) if meta0.get("duration") is not None else None,
            "media_url": str(meta0["media_url"]) if meta0.get("media_url") else None,
            "source_url": str(meta0["source_url"]) if meta0.get("source_url") else None,
        }

    def knowledge_graph(self, max_concepts: int = 60) -> dict:
        """构建并返回知识图谱（文档—概念共现图）。"""
        from .graph import build_graph

        if self.index is None:
            return {"nodes": [], "edges": [], "stats": {"doc_count": 0, "concept_count": 0}}
        return build_graph(list(self.index.docstore.docs.values()), max_concepts=max_concepts)

    def mindmap(self, name: str, max_concepts: int = 24) -> dict:
        """构建单篇文档的思维导图数据。

        只取属于该文档的片段，概念与连线都在这一篇内部生成，不会把整个知识库的
        概念堆到一张图里。供界面的独立思维导图窗口使用。
        """
        from .graph import build_graph

        empty_stats = {"doc_count": 0, "chunk_count": 0, "concept_count": 0, "edge_count": 0}
        empty = {"found": False, "name": name, "nodes": [], "edges": [], "stats": empty_stats}
        if self.index is None:
            return empty

        nodes = [
            node
            for node in self.index.docstore.docs.values()
            if str((node.metadata or {}).get("source_name", "")) == name
        ]
        if not nodes:
            return empty

        graph = build_graph(nodes, max_concepts=max_concepts)
        return {"found": True, "name": name, **graph}

    def compare(self, question: str) -> dict:
        """跨文档对比问答：强制多来源取证后生成结构化对比答案。"""
        from .compare import compare as run_compare

        return run_compare(self, question).to_dict()

    def ask(self, question: str, web_fallback: bool | None = None) -> AnswerResult:
        """提问，返回带来源引用的答案及检索过程调试信息。

        当知识库无依据且允许联网兜底时，自动联网搜索并用网络资料作答；
        每条引用通过 ``origin`` 标明来自知识库还是网络。
        """
        allow_web = settings.web_fallback if web_fallback is None else web_fallback
        started = time.perf_counter()

        if self.index is None:
            if allow_web:
                return self._web_answer(
                    question, debug={"empty_kb": True, "hits": [], "retries": 0}, started=started
                )
            return AnswerResult(
                status="refused",
                answer="",
                citations=[],
                message="知识库为空，请先导入资料（knowledge-qa import）。",
                debug={"empty_kb": True},
                source="none",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )

        if self._graph is None:
            self._graph = build_agent(self.index, Settings.llm, settings)

        state = self._graph.invoke(
            {
                "question": question,
                "hits": [],
                "relevant": False,
                "answer": "",
                "citations": [],
                "citation_valid": False,
                "retries": 0,
                "debug": {},
            }
        )
        debug = dict(state.get("debug", {}))
        debug["hits"] = state.get("hits", [])
        debug["retries"] = state.get("retries", 0)
        result = AnswerResult(
            status=state.get("status", "refused"),
            answer=state.get("answer", ""),
            citations=state.get("citations", []),
            message=state.get("message", ""),
            debug=debug,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            source="knowledge_base" if state.get("status") == "ok" else "none",
        )
        if result.status == "refused" and allow_web:
            return self._web_answer(question, debug=debug, started=started)
        return result

    def _web_answer(self, question: str, debug: dict | None, started: float) -> AnswerResult:
        """知识库无依据时联网取证：搜索 → 抓正文 → 生成带来源标注的答案。"""
        from .prompts.templates import WEB_ANSWER_PROMPT
        from .websearch import WebSearcher

        info = dict(debug or {})
        searcher = WebSearcher(
            top_k=settings.web_search_top_k,
            timeout=settings.web_search_timeout,
            fetch_pages=settings.web_fetch_pages,
        )
        outcome = searcher.search(question)
        info["web_search"] = {
            "query": outcome.query,
            "engine": outcome.engine,
            "result_count": len(outcome.evidences),
            "error": outcome.error,
        }
        info["origin"] = "web"
        info["web_fallback"] = True
        info["hits"] = [
            {
                "source_name": e.title or e.url,
                "text": (e.content or e.snippet)[:400],
                "vector_score": None,
                "origin": "web",
                "url": e.url,
                "title": e.title,
                "page_label": None,
                "timestamp": None,
                "media_url": None,
            }
            for e in outcome.evidences
        ]
        if not outcome.ok:
            return AnswerResult(
                status="refused",
                answer="",
                citations=[],
                message="知识库中没有相关信息；联网搜索也未取到可用资料，因此不作答。",
                debug=info,
                source="none",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )

        blocks = []
        for i, e in enumerate(outcome.evidences, start=1):
            body = (e.content or e.snippet)[:1200]
            blocks.append(f"【{i}】{e.title}\n来源：{e.url}\n内容：{body}")
        prompt = WEB_ANSWER_PROMPT.format(context="\n\n".join(blocks), question=question)
        answer = Settings.llm.complete(prompt).text.strip()

        citations = []
        for n in sorted({int(x) for x in re.findall(r"\[(\d+)\]", answer)}):
            if 1 <= n <= len(outcome.evidences):
                c = outcome.evidences[n - 1].to_dict()
                c["quote"] = (c.get("text") or "")[:120]
                c["page_label"] = None
                c["timestamp"] = None
                citations.append(c)
        return AnswerResult(
            status="ok",
            answer=answer,
            citations=citations,
            message="",
            debug=info,
            source="web",
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )
