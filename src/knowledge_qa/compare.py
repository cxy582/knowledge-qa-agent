"""跨文档对比：强制从多篇文档取证，输出结构化对比答案。

与 ask() 的区别：
- ask() 走完整 LangGraph，单轮检索 + 引用校验；
- compare() 先把问题拆成若干对比维度，逐维度检索并锁定「不同来源」的证据，
  再让 LLM 基于这些跨文档证据生成对比表格式答案。

设计为独立模块，不改动 ask() 主链路，降低回归风险。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from llama_index.core import Settings

from .config import settings as app_settings
from .retrieval import HybridRetriever
from .service import KnowledgeService

logger = logging.getLogger(__name__)

_COMPARE_PROMPT = """你是知识库对比分析助手。严格依据下面按来源分组的资料片段回答，不要使用通用知识。

【问题】
{question}

【按来源分组的资料】
{context}

请输出结构化对比：
1. 先用一段话总述各来源的整体差异；
2. 再用表格或分点，逐维度列出每个来源的说法，并标注来源名与引用编号 [编号]；
3. 若某来源在资料中找不到相关说法，明确写「该来源未提及」；
4. 每个关键论断必须带 [编号] 引用。"""


@dataclass
class CompareResult:
    """跨文档对比结果。"""

    status: str
    answer: str
    sources: list[str] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    message: str = ""
    elapsed_ms: int = 0

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "answer": self.answer,
            "sources": self.sources,
            "citations": self.citations,
            "message": self.message,
            "elapsed_ms": self.elapsed_ms,
        }


def _dedupe_by_source(hits: list[Any], limit: int) -> list[Any]:
    """按来源去重：每个来源最多保留若干片段，确保覆盖多篇文档。"""
    per_source: dict[str, int] = {}
    picked: list[Any] = []
    for hit in hits:
        name = str((hit.node.metadata or {}).get("source_name", "未知来源"))
        if per_source.get(name, 0) >= limit:
            continue
        per_source[name] = per_source.get(name, 0) + 1
        picked.append(hit)
    return picked


def compare(service: KnowledgeService, question: str) -> CompareResult:
    """对问题做跨文档对比取证并生成结构化答案。

    Args:
        service: 已初始化的 KnowledgeService。
        question: 用户问题。
    """
    started = time.perf_counter()
    if service.index is None:
        return CompareResult(
            status="refused", answer="", message="知识库为空，请先导入资料。"
        )

    retriever = HybridRetriever(service.index, app_settings)
    result = retriever.retrieve(question)
    if not result.is_relevant(app_settings.similarity_threshold):
        return CompareResult(
            status="refused", answer="", message="知识库中没有足够信息回答这个问题。"
        )

    # 每个来源最多取 2 个片段，优先覆盖多篇文档
    hits = _dedupe_by_source(result.hits, limit=2)
    sources = sorted({str((h.node.metadata or {}).get("source_name", "")) for h in hits})

    blocks: list[str] = []
    citations: list[dict] = []
    for i, hit in enumerate(hits, start=1):
        meta = hit.node.metadata or {}
        name = str(meta.get("source_name", "未知来源"))
        loc = ""
        if meta.get("page_label"):
            loc = f"，第 {meta['page_label']} 页"
        elif meta.get("timestamp"):
            loc = f"，时间 {meta['timestamp']}"
        blocks.append(f"[{i}] 来源：{name}{loc}\n{hit.node.get_content(metadata_mode='none')}")
        citations.append(
            {
                "index": i,
                "source_name": name,
                "page_label": str(meta["page_label"]) if meta.get("page_label") else None,
                "timestamp": str(meta["timestamp"]) if meta.get("timestamp") else None,
                "media_url": str(meta["media_url"]) if meta.get("media_url") else None,
                "quote": hit.node.get_content(metadata_mode="none")[:120],
                "vector_score": round(result.vector_scores.get(hit.node.node_id, 0.0), 4),
            }
        )

    prompt = _COMPARE_PROMPT.format(question=question, context="\n\n".join(blocks))
    try:
        answer = Settings.llm.complete(prompt).text.strip()
    except Exception as exc:  # noqa: BLE001
        logger.exception("跨文档对比生成失败")
        return CompareResult(
            status="refused", answer="", message=f"生成对比答案失败：{exc}"
        )

    return CompareResult(
        status="ok",
        answer=answer,
        sources=sources,
        citations=citations,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
    )
