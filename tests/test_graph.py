"""知识图谱构建测试：纯函数，不依赖真实知识库。"""

from __future__ import annotations

from knowledge_qa.graph import build_graph
from llama_index.core.schema import TextNode


def _node(text: str, source: str) -> TextNode:
    return TextNode(text=text, metadata={"source_name": source})


def test_build_graph_basic() -> None:
    nodes = [
        _node("项目管理分为启动、规划、执行、监控、收尾五个阶段。项目管理需要明确目标。", "项目管理入门.md"),
        _node("RAG 是检索增强生成，向量检索与关键词检索结合。项目管理也用到检索。", "RAG技术笔记.md"),
    ]
    data = build_graph(nodes)
    ids = {n["id"] for n in data["nodes"]}
    assert "doc:项目管理入门.md" in ids
    assert "doc:RAG技术笔记.md" in ids
    assert any(n["id"].startswith("doc:") is False for n in data["nodes"])  # 有概念节点

    kinds = {e.get("kind") for e in data["edges"]}
    assert data["edges"]  # 至少有边
    assert "doc-concept" in kinds  # 文档—概念边始终存在

    st = data["stats"]
    assert st["doc_count"] == 2
    assert st["concept_count"] > 0


def test_build_graph_concept_extraction_filters_stopwords() -> None:
    nodes = [_node("我们和他们在这个那个可以需要进行通过并且所以。", "a.md")]
    data = build_graph(nodes)
    concepts = [n["label"] if "label" in n else n["id"] for n in data["nodes"]]
    # 停用词不应成为概念节点
    assert not any("我们" in str(c) or "这个" in str(c) for c in concepts)


def test_build_graph_empty() -> None:
    data = build_graph([])
    assert data["nodes"] == []
    assert data["edges"] == []
    assert data["stats"]["doc_count"] == 0
