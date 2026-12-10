"""LangGraph Agent 的状态定义。"""

from __future__ import annotations

from typing import Any, TypedDict


class Hit(TypedDict):
    """一条检索片段（序列化后放入状态，便于传递）。"""

    text: str
    source_name: str
    source_path: str
    source_type: str
    page_label: str | None
    # 视频 / 音频片段时间窗口（文本来源为空）
    timestamp: str | None
    start_time: float | None
    end_time: float | None
    media_url: str | None
    # 可视化用：原始余弦相似度（BM25 独有片段为 None）与 RRF 排名分
    vector_score: float | None
    rrf_score: float


class Citation(TypedDict):
    """一条引用来源。"""

    index: int
    source_name: str
    page_label: str | None
    timestamp: str | None
    start_time: float | None
    media_url: str | None
    quote: str


class AgentState(TypedDict, total=False):
    """Agent 全流程状态。

    流程：question → rewritten_query → hits → relevant → answer
          → citations → citation_valid → status
    """

    question: str
    rewritten_query: str
    hits: list[Hit]
    relevant: bool
    answer: str
    citations: list[Citation]
    citation_valid: bool
    retries: int
    status: str  # "ok" | "refused"
    message: str
    error: str
    debug: dict[str, Any]  # 检索过程可视化数据
