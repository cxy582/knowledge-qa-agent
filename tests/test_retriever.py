"""检索层回归测试：RRF 排名分与余弦相似度不能混用。"""

from llama_index.core.schema import NodeWithScore, TextNode

from knowledge_qa.retrieval import HybridRetriever, RetrievalResult


def _hit(node_id: str, score: float) -> NodeWithScore:
    node = TextNode(text=f"内容 {node_id}", id_=node_id)
    return NodeWithScore(node=node, score=score)


def test_rrf_does_not_mutate_original_scores():
    """回归：早期版本原地改写 hit.score，把 0.58 的相似度覆盖成 0.016。"""
    vector_hits = [_hit("a", 0.58), _hit("b", 0.40)]
    bm25_hits = [_hit("b", 3.2), _hit("a", 1.1)]

    fused = HybridRetriever._reciprocal_rank_fusion([vector_hits, bm25_hits])

    assert vector_hits[0].score == 0.58, "原始向量相似度不应被 RRF 覆盖"
    assert bm25_hits[0].score == 3.2, "BM25 分数同样不应被覆盖"
    assert all((h.score or 0) < 0.1 for h in fused), "融合结果应为 RRF 排名分"
    assert {h.node.node_id for h in fused} == {"a", "b"}


def test_relevance_uses_vector_score_not_rrf():
    """回归：拿 RRF 分（约 0.03）去比 0.30 阈值，会导致任何问题都被拒答。"""
    relevant = RetrievalResult(hits=[_hit("a", 0.016)], best_vector_score=0.58)
    irrelevant = RetrievalResult(hits=[_hit("a", 0.016)], best_vector_score=0.22)

    assert relevant.is_relevant(0.30) is True
    assert irrelevant.is_relevant(0.30) is False


def test_result_supports_list_like_access():
    """检索结果仍可按列表方式遍历，保持调用方兼容。"""
    result = RetrievalResult(hits=[_hit("a", 0.016), _hit("b", 0.015)], best_vector_score=0.6)

    assert len(result) == 2
    assert result[0].node.node_id == "a"
    assert [h.node.node_id for h in result] == ["a", "b"]
