"""跨文档对比测试：验证按来源去重的取证逻辑。"""

from __future__ import annotations

from types import SimpleNamespace

from knowledge_qa.compare import _dedupe_by_source


def _hit(source: str, score: float):
    node = SimpleNamespace(metadata={"source_name": source})
    return SimpleNamespace(node=node, score=score)


def test_dedupe_by_source_limits_per_source() -> None:
    hits = [
        _hit("A.md", 0.9),
        _hit("A.md", 0.8),
        _hit("A.md", 0.7),
        _hit("B.md", 0.6),
        _hit("B.md", 0.5),
        _hit("C.md", 0.4),
    ]
    picked = _dedupe_by_source(hits, limit=2)
    names = [h.node.metadata["source_name"] for h in picked]
    assert names == ["A.md", "A.md", "B.md", "B.md", "C.md"]


def test_dedupe_by_source_single_doc() -> None:
    hits = [_hit("A.md", 0.9), _hit("A.md", 0.8)]
    assert len(_dedupe_by_source(hits, limit=1)) == 1
