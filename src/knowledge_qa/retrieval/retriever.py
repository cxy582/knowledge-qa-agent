"""检索层：向量 + BM25 混合检索，RRF 融合，阈值拒答。"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import BaseNode, NodeWithScore
from llama_index.retrievers.bm25 import BM25Retriever

from ..config import Settings

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """一次检索的结果。

    注意两种分数的量纲不同，不能混用：

    - ``hits[i].score`` 是 RRF 排名分（约 0.016~0.033），**只用于排序**；
    - ``best_vector_score`` 是原始余弦相似度（0~1），**用于判断是否相关**。

    早期版本拿 RRF 分去比相似度阈值，导致任何问题都被误判为不相关。
    """

    hits: list[NodeWithScore]
    best_vector_score: float
    # node_id -> 原始余弦相似度，供界面展示每条证据的相关度
    vector_scores: dict[str, float] = field(default_factory=dict)

    def is_relevant(self, threshold: float) -> bool:
        """判断召回结果是否达到最低相关度，否则触发拒答。"""
        return bool(self.hits) and self.best_vector_score >= threshold

    # 兼容按列表方式使用检索结果（for / len / 下标）
    def __iter__(self):
        return iter(self.hits)

    def __len__(self) -> int:
        return len(self.hits)

    def __getitem__(self, index):
        return self.hits[index]


class HybridRetriever:
    """混合检索器：同时用向量与关键词召回，再做倒数排名融合。"""

    def __init__(self, index: VectorStoreIndex, settings: Settings) -> None:
        self.settings = settings
        self.vector_retriever = index.as_retriever(
            similarity_top_k=settings.similarity_top_k
        )
        nodes = list(index.docstore.docs.values())
        # BM25 要求 k <= 节点数；小知识库自动下调，避免运行时告警
        bm25_k = max(1, min(settings.similarity_top_k, len(nodes)))
        self.bm25_retriever = BM25Retriever.from_defaults(
            nodes=nodes, similarity_top_k=bm25_k
        )

    def retrieve(self, query: str) -> RetrievalResult:
        """返回融合后的候选片段（已按 RRF 相关度排序）。"""
        vector_hits = self.vector_retriever.retrieve(query)
        # 必须在融合前取原始分数：融合会生成全新的 NodeWithScore，
        # 其 score 是 RRF 排名分，量纲与余弦相似度完全不同。
        best_vector_score = max(
            (h.score or 0.0) for h in vector_hits
        ) if vector_hits else 0.0
        bm25_hits = self.bm25_retriever.retrieve(query)
        fused = self._reciprocal_rank_fusion([vector_hits, bm25_hits])
        return RetrievalResult(
            hits=fused[: self.settings.similarity_top_k],
            best_vector_score=best_vector_score,
            vector_scores={
                h.node.node_id: float(h.score or 0.0) for h in vector_hits
            },
        )

    @staticmethod
    def _reciprocal_rank_fusion(
        result_lists: list[list[NodeWithScore]], k: int = 60
    ) -> list[NodeWithScore]:
        """RRF：按各列表中的名次累加分数，同名节点合并。"""
        scores: dict[str, float] = defaultdict(float)
        node_map: dict[str, BaseNode] = {}

        for results in result_lists:
            for rank, hit in enumerate(results, start=1):
                node_id = hit.node.node_id
                scores[node_id] += 1.0 / (k + rank)
                # 只保存底层 node，不复用 hit 对象
                node_map.setdefault(node_id, hit.node)

        # 构造全新对象，避免原地改写原始检索结果的 score
        fused = [
            NodeWithScore(node=node_map[node_id], score=score)
            for node_id, score in scores.items()
        ]
        return sorted(fused, key=lambda h: h.score or 0.0, reverse=True)
