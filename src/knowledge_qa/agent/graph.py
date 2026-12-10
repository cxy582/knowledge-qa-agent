"""LangGraph 编排：改写 → 检索 → 相关性判定 → 生成 → 引用校验 → 重试/拒答。"""

from __future__ import annotations

import logging
import re

from langgraph.graph import END, StateGraph
from llama_index.core import VectorStoreIndex
from llama_index.core.llms import LLM

from ..config import Settings
from ..prompts import ANSWER_PROMPT, REWRITE_PROMPT, VALIDATE_PROMPT
from ..retrieval import HybridRetriever
from .state import AgentState, Citation, Hit

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[(\d+)\]")
_NO_INFO_MARKERS = ("知识库中没有", "没有足够信息", "无法回答")


def is_no_info_answer(answer: str) -> bool:
    """判断答案是否表达了「知识库无相关信息」，用于统一拒答状态。

    抽成模块级函数便于单元测试；生成阶段（validate）与收尾阶段（finish）
    共用同一套判定，避免语义与状态不一致。
    """
    return any(marker in answer for marker in _NO_INFO_MARKERS)


def _hits_to_dict(
    hits: list, vector_scores: dict[str, float] | None = None
) -> list[Hit]:
    """把 NodeWithScore 序列化为状态可传递的 dict（含可视化所需分数）。"""
    vector_scores = vector_scores or {}
    result: list[Hit] = []
    for i, hit in enumerate(hits, start=1):
        meta = hit.node.metadata or {}
        node_id = hit.node.node_id
        result.append(
            {
                "text": hit.node.get_content(metadata_mode="none"),
                "source_name": str(meta.get("source_name", "未知来源")),
                "source_path": str(meta.get("source_path", "")),
                "source_type": str(meta.get("source_type", "unknown")),
                "page_label": str(meta["page_label"]) if meta.get("page_label") else None,
                "timestamp": str(meta["timestamp"]) if meta.get("timestamp") else None,
                "start_time": (
                    float(meta["start_time"]) if meta.get("start_time") is not None else None
                ),
                "end_time": (
                    float(meta["end_time"]) if meta.get("end_time") is not None else None
                ),
                "media_url": str(meta["media_url"]) if meta.get("media_url") else None,
                "vector_score": (
                    round(vector_scores[node_id], 4)
                    if node_id in vector_scores
                    else None
                ),
                "rrf_score": round(float(hit.score or 0.0), 6),
            }
        )
    return result


def _build_context(hits: list[Hit]) -> str:
    """构造带编号的上下文，编号即引用角标。"""
    blocks = []
    for i, hit in enumerate(hits, start=1):
        if hit.get("timestamp"):
            loc = f"，视频时间 {hit['timestamp']}"
        elif hit["page_label"]:
            loc = f"，第 {hit['page_label']} 页"
        else:
            loc = ""
        header = f"[{i}] 来源：{hit['source_name']}{loc}"
        blocks.append(f"{header}\n{hit['text']}")
    return "\n\n".join(blocks)


def _extract_citations(answer: str, hits: list[Hit]) -> list[Citation]:
    """从回答中提取实际用到的引用，附原文片段。"""
    citations: list[Citation] = []
    for index in sorted({int(n) for n in _CITATION_RE.findall(answer)}):
        if 1 <= index <= len(hits):
            hit = hits[index - 1]
            citations.append(
                {
                    "index": index,
                    "source_name": hit["source_name"],
                    "page_label": hit["page_label"],
                    "timestamp": hit.get("timestamp"),
                    "start_time": hit.get("start_time"),
                    "media_url": hit.get("media_url"),
                    "quote": hit["text"][:120],
                }
            )
    return citations


def build_agent(index: VectorStoreIndex, llm: LLM, settings: Settings):
    """构造并返回编译好的 LangGraph 可执行图。"""
    retriever = HybridRetriever(index, settings)

    # ---- 节点函数 ----

    def rewrite_query(state: AgentState) -> dict:
        try:
            prompt = REWRITE_PROMPT.format(question=state["question"])
            rewritten = llm.complete(prompt).text.strip()
            return {"rewritten_query": rewritten or state["question"]}
        except Exception as exc:  # noqa: BLE001
            logger.warning("查询改写失败，回退到原问题: %s", exc)
            return {"rewritten_query": state["question"]}

    def retrieve(state: AgentState) -> dict:
        result = retriever.retrieve(state["rewritten_query"])
        relevant = result.is_relevant(settings.similarity_threshold)
        logger.info(
            "检索到 %d 条候选，最高向量相似度 %.4f，阈值 %.2f → %s",
            len(result.hits),
            result.best_vector_score,
            settings.similarity_threshold,
            "相关" if relevant else "拒答",
        )
        return {
            "hits": _hits_to_dict(result.hits, result.vector_scores),
            "relevant": relevant,
            "debug": {
                "rewritten_query": state.get("rewritten_query", state["question"]),
                "best_vector_score": round(result.best_vector_score, 4),
                "threshold": settings.similarity_threshold,
                "relevant": relevant,
                "candidate_count": len(result.hits),
            },
        }

    def generate(state: AgentState) -> dict:
        context = _build_context(state["hits"])
        prompt = ANSWER_PROMPT.format(context=context, question=state["question"])
        answer = llm.complete(prompt).text.strip()
        return {"answer": answer}

    def validate_citations(state: AgentState) -> dict:
        answer = state["answer"]
        # 拒答语义直接通过校验
        if is_no_info_answer(answer):
            return {"citation_valid": True}
        numbers = [int(n) for n in _CITATION_RE.findall(answer)]
        valid = bool(numbers) and all(1 <= n <= len(state["hits"]) for n in numbers)
        return {"citation_valid": valid}

    def retry_generate(state: AgentState) -> dict:
        """重试：收紧提示，强调必须带引用。"""
        context = _build_context(state["hits"])
        strict_prompt = ANSWER_PROMPT.format(
            context=context, question=state["question"]
        ) + "\n\n注意：上次回答缺少合法引用编号，这次必须为每个论断标注 [编号]。"
        answer = llm.complete(strict_prompt).text.strip()
        return {"answer": answer, "retries": state.get("retries", 0) + 1}

    def refuse(state: AgentState) -> dict:
        return {
            "status": "refused",
            "message": "知识库中没有足够信息回答这个问题，请尝试导入更多相关资料。",
        }

    def finish(state: AgentState) -> dict:
        # LLM 在生成阶段已表达「知识库中没有足够信息」时，语义上就是拒答。
        # 若仍标记 ok，会出现「答案说不知道、状态却是 ok、评测判失败」的不一致，
        # 前端也会把它当成正常答案展示。这里统一转成 refused，保证三处行为一致。
        answer = state["answer"]
        if is_no_info_answer(answer):
            return {
                "status": "refused",
                "message": "知识库中没有足够信息回答这个问题，请尝试导入更多相关资料。",
                "citations": [],
            }
        return {
            "status": "ok",
            "citations": _extract_citations(answer, state["hits"]),
        }

    # ---- 路由函数 ----

    def after_retrieve(state: AgentState) -> str:
        return "generate" if state["relevant"] else "refuse"

    def after_validate(state: AgentState) -> str:
        if state["citation_valid"]:
            return "finish"
        if state.get("retries", 0) < settings.max_retries:
            return "retry"
        return "refuse"

    # ---- 组装图 ----

    workflow = StateGraph(AgentState)
    workflow.add_node("rewrite", rewrite_query)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    workflow.add_node("retry", retry_generate)
    workflow.add_node("validate", validate_citations)
    workflow.add_node("refuse", refuse)
    workflow.add_node("finish", finish)

    workflow.set_entry_point("rewrite")
    workflow.add_edge("rewrite", "retrieve")
    workflow.add_conditional_edges(
        "retrieve", after_retrieve, {"generate": "generate", "refuse": "refuse"}
    )
    workflow.add_edge("generate", "validate")
    workflow.add_conditional_edges(
        "validate",
        after_validate,
        {"finish": "finish", "retry": "retry", "refuse": "refuse"},
    )
    workflow.add_edge("retry", "validate")
    workflow.add_edge("refuse", END)
    workflow.add_edge("finish", END)

    return workflow.compile()
