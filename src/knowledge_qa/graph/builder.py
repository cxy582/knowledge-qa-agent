"""从知识库片段构建「文档—概念」共现知识图谱。

设计取舍：
- **零新增依赖**：不引入 jieba 等分词库，用中文 n-gram + 停用字过滤抽取候选概念。
  对中文笔记场景够用，且保持项目「pip install 即可跑」的轻量性。
- **二分图 + 概念共现**：节点分「文档」与「概念」两类；文档与其概念连边，
  同一片段内共现的概念之间也连边。这样既能看单篇文档的主题，也能看到
  跨文档共享的概念（正是「跨文档对比」的可视化基础）。
- **纯函数 + 可注入节点列表**：便于单元测试，不依赖真实知识库。
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

# 中文连续串
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]{2,}")
# 英文 / 数字单词
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_-]{1,}")

# 高频无意义字：含这些字的 n-gram 直接丢弃，显著降低噪音
_STOP_CHARS = set(
    "的了和是在与有为对这个我们你它其及等或以并但如则那这中就都很也更而同时又一种通过进行对"
    "于可以需要能够把被从到让使给向为所能将已才只再还即若非上下之间其此彼该各某每"
    "一二三四五六七八九十两几数多个种些类前后大小新老多少好坏"
)
# 常见无意义 2-gram（兜底）
_STOP_GRAMS = {
    "我们", "你们", "他们", "这个", "那个", "一个", "一种", "可以", "需要",
    "进行", "通过", "以及", "并且", "但是", "所以", "因为", "如果", "已经",
    "不是", "就是", "这样", "那样", "什么", "怎么", "如何", "为什么", "其中",
}


def _extract_concepts(text: str, top_k: int = 12) -> list[str]:
    """从一段文本抽取候选概念，按频次取前 top_k。

    中文没有天然空格，纯 n-gram 滑窗会产生「大语 / 言模」这类错位碎片。
    这里的折中方案：按停用字把连续中文串切成「词块」，只把长度 2~6 的
    完整词块当作概念，不做滑窗。配合英文单词，能较干净地保留
    「信息检索」「项目管理」等完整短语，且无需引入 jieba 依赖。
    """
    counts: Counter[str] = Counter()

    for run in _CJK_RUN.findall(text):
        # 用停用字当分隔符，把长串切成候选词块
        for chunk in re.split(f"[{''.join(sorted(_STOP_CHARS))}]+", run):
            if 2 <= len(chunk) <= 6 and chunk not in _STOP_GRAMS:
                counts[chunk] += 1

    for word in _WORD.findall(text):
        w = word.lower()
        if w not in _STOP_GRAMS and len(w) >= 2:
            counts[w] += 1

    return [term for term, _ in counts.most_common(top_k)]


def build_graph(
    nodes: list[Any],
    max_concepts: int = 60,
    min_doc_freq: int = 1,
) -> dict:
    """从节点列表构建知识图谱。

    Args:
        nodes: LlamaIndex 节点（需有 ``metadata`` 与 ``get_content``）。
        max_concepts: 保留的概念节点上限（按跨片段文档频次排序）。
        min_doc_freq: 概念至少出现在几个片段中才保留。

    Returns:
        ``{"nodes": [...], "edges": [...], "stats": {...}}``，可直接序列化为 JSON。
    """
    doc_chunks: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        meta = getattr(node, "metadata", {}) or {}
        name = str(meta.get("source_name", "未知来源"))
        text = node.get_content(metadata_mode="none") if hasattr(node, "get_content") else str(node)
        doc_chunks[name].append(text)

    # 概念 -> 出现在哪些文档；片段级共现计数
    concept_docs: dict[str, set[str]] = defaultdict(set)
    chunk_concepts: list[set[str]] = []
    for name, chunks in doc_chunks.items():
        for chunk in chunks:
            concepts = _extract_concepts(chunk)
            chunk_concepts.append(set(concepts))
            for c in concepts:
                concept_docs[c].add(name)

    # 按「跨文档数」优先、再按总出现次数排序，保证跨文档共享概念被保留
    concept_score = {
        c: (len(docs), sum(1 for s in chunk_concepts if c in s))
        for c, docs in concept_docs.items()
    }
    kept = sorted(
        (c for c, (df, _) in concept_score.items() if df >= min_doc_freq),
        key=lambda c: (concept_score[c][0], concept_score[c][1]),
        reverse=True,
    )[:max_concepts]
    kept_set = set(kept)

    graph_nodes: list[dict] = []
    for i, name in enumerate(sorted(doc_chunks)):
        graph_nodes.append(
            {"id": f"doc:{name}", "label": name, "type": "doc", "size": len(doc_chunks[name])}
        )
    for c in kept:
        graph_nodes.append(
            {
                "id": f"concept:{c}",
                "label": c,
                "type": "concept",
                "size": concept_score[c][1],
                "doc_count": concept_score[c][0],
            }
        )

    edges: list[dict] = []
    seen_edges: set[tuple[str, str]] = set()

    def add_edge(source: str, target: str, weight: float, kind: str) -> None:
        if source == target:
            return
        key = tuple(sorted((source, target)))
        if key in seen_edges:
            return
        seen_edges.add(key)
        edges.append({"source": source, "target": target, "weight": round(weight, 3), "kind": kind})

    # 文档 — 概念 边：权重 = 该概念在该文档片段中出现的次数
    for c in kept:
        for name in concept_docs[c]:
            count = sum(1 for chunk in doc_chunks[name] if c in _extract_concepts(chunk))
            add_edge(f"doc:{name}", f"concept:{c}", max(1, count), "doc-concept")

    # 概念—概念共现边：同一片段内共同出现
    cooccur: Counter[tuple[str, str]] = Counter()
    for concepts in chunk_concepts:
        relevant = sorted(c for c in concepts if c in kept_set)
        for i, a in enumerate(relevant):
            for b in kept_set:
                if a < b and b in concepts:
                    cooccur[(a, b)] += 1
    for (a, b), weight in cooccur.items():
        if weight >= 2:  # 只保留稳定共现，降低噪音
            add_edge(f"concept:{a}", f"concept:{b}", weight, "cooccur")

    return {
        "nodes": graph_nodes,
        "edges": edges,
        "stats": {
            "doc_count": len(doc_chunks),
            "chunk_count": len(nodes),
            "concept_count": len(kept),
            "edge_count": len(edges),
        },
    }


def get_graph(index: Any, **kwargs: Any) -> dict:
    """从 VectorStoreIndex 构建图谱的便捷入口。"""
    nodes = list(index.docstore.docs.values())
    return build_graph(nodes, **kwargs)
