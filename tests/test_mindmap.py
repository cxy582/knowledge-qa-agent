"""单文档思维导图测试：每篇文档的概念独立成图，不互相堆积。"""

from __future__ import annotations

from types import SimpleNamespace

from knowledge_qa.service import KnowledgeService
from llama_index.core.schema import TextNode


def _node(text: str, source: str) -> TextNode:
    return TextNode(text=text, metadata={"source_name": source})


def _service(nodes: list[TextNode]) -> KnowledgeService:
    """只注入假索引，避免真实模型与磁盘索引。"""
    service = KnowledgeService.__new__(KnowledgeService)
    service._index = SimpleNamespace(
        docstore=SimpleNamespace(docs={str(i): node for i, node in enumerate(nodes)})
    )
    return service


def test_mindmap_only_contains_requested_document() -> None:
    nodes = [
        _node("项目管理分为启动规划执行监控收尾五个阶段，项目管理需要明确目标。", "项目管理入门.md"),
        _node("检索增强生成结合向量检索与关键词检索，混合检索提升召回效果。", "RAG技术笔记.md"),
    ]
    data = _service(nodes).mindmap("RAG技术笔记.md")

    assert data["found"] is True
    assert data["name"] == "RAG技术笔记.md"
    doc_ids = [n["id"] for n in data["nodes"] if n["id"].startswith("doc:")]
    assert doc_ids == ["doc:RAG技术笔记.md"]
    assert data["stats"]["doc_count"] == 1
    assert data["stats"]["chunk_count"] == 1
    assert data["stats"]["concept_count"] > 0
    assert all(
        e["source"].startswith("doc:RAG技术笔记.md") or e["target"].startswith("doc:RAG技术笔记.md")
        or e["kind"] == "cooccur"
        for e in data["edges"]
    )
    assert "项目管理入门.md" not in [n["label"] for n in data["nodes"]]


def test_mindmap_of_other_document_is_independent() -> None:
    nodes = [
        _node("项目管理分为启动规划执行监控收尾五个阶段，项目管理需要明确目标。", "项目管理入门.md"),
        _node("检索增强生成结合向量检索与关键词检索，混合检索提升召回效果。", "RAG技术笔记.md"),
    ]
    other = _service(nodes).mindmap("项目管理入门.md")
    assert other["found"] is True
    assert [n["id"] for n in other["nodes"] if n["id"].startswith("doc:")] == [
        "doc:项目管理入门.md"
    ]


def test_mindmap_unknown_document() -> None:
    data = _service([_node("一些内容", "a.md")]).mindmap("不存在.md")
    assert data["found"] is False
    assert data["nodes"] == []
    assert data["edges"] == []


def test_mindmap_empty_index() -> None:
    svc = KnowledgeService.__new__(KnowledgeService)
    svc._index = None
    svc.index_manager = SimpleNamespace(load=lambda: None)
    assert svc.mindmap("a.md")["found"] is False
