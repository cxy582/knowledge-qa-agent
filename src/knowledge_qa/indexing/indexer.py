"""索引层：分块 → 向量索引 → 持久化，支持增量导入。"""

from __future__ import annotations

import logging
from pathlib import Path

from llama_index.core import (
    Document,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode

from ..config import Settings

logger = logging.getLogger(__name__)


class KnowledgeIndex:
    """封装索引的构建、加载与增量更新。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.storage_dir: Path = settings.storage_dir
        self._index: VectorStoreIndex | None = None

    def exists(self) -> bool:
        """判断持久化索引是否已存在。"""
        return (self.storage_dir / "index_store.json").exists()

    def build(
        self, documents: list[Document], persist: bool = True
    ) -> VectorStoreIndex:
        """从零构建索引（会覆盖已有索引）。"""
        if not documents:
            raise ValueError("没有可索引的文档，请先导入资料。")

        splitter = SentenceSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        storage_context = StorageContext.from_defaults()
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            transformations=[splitter],
            show_progress=True,
        )
        if persist:
            self._persist(index)
        self._index = index
        logger.info("索引构建完成：%d 篇文档", len(documents))
        return index

    def add(self, documents: list[Document]) -> VectorStoreIndex:
        """增量导入：加载已有索引并插入新文档。"""
        if not documents:
            return self.load()

        index = self.load()
        if index is None:
            return self.build(documents)

        splitter = SentenceSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        nodes: list[BaseNode] = splitter.get_nodes_from_documents(documents)
        index.insert_nodes(nodes)
        self._persist(index)
        self._index = index
        logger.info("增量导入完成：新增 %d 篇文档", len(documents))
        return index

    def load(self) -> VectorStoreIndex | None:
        """从磁盘加载索引；不存在则返回 None。"""
        if self._index is not None:
            return self._index
        if not self.exists():
            return None
        storage_context = StorageContext.from_defaults(persist_dir=str(self.storage_dir))
        self._index = load_index_from_storage(storage_context)
        return self._index

    def _persist(self, index: VectorStoreIndex) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        index.storage_context.persist(persist_dir=str(self.storage_dir))
