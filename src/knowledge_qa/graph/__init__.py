"""知识图谱模块：从知识库文档片段抽取概念并构建共现关系图。"""

from .builder import build_graph, get_graph

__all__ = ["build_graph", "get_graph"]
