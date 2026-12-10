"""导入层抽象：所有来源统一产出带来源元数据的 Document。"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

from llama_index.core import Document


def _stable_id(text: str, source: str) -> str:
    """基于内容+来源生成稳定的 doc_id，避免重复导入产生重复文档。"""
    raw = f"{source}::{text[:200]}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()  # noqa: S324


def normalize_documents(
    documents: list[Document],
    source_type: str,
) -> list[Document]:
    """统一注入来源元数据，供检索与引用溯源使用。

    每条 Document 保证包含：
        source_type  - local / web / note
        source_name  - 可读的来源名（文件名或 URL）
        source_path  - 原始路径或 URL
        page_label   - 页码（PDF 有，其他来源为 None）
        imported_at  - 导入时间
        doc_id       - 稳定 ID
    """
    now = datetime.now().isoformat(timespec="seconds")
    normalized: list[Document] = []

    for doc in documents:
        if not doc.text or not doc.text.strip():
            continue

        meta = dict(doc.metadata or {})
        source_name = str(meta.get("file_name") or meta.get("URL") or meta.get("source") or "unknown")
        source_path = str(meta.get("file_path") or meta.get("URL") or source_name)

        meta.update(
            {
                "source_type": meta.get("source_type", source_type),
                "source_name": source_name,
                "source_path": source_path,
                "page_label": meta.get("page_label"),
                "imported_at": now,
            }
        )
        doc.metadata = meta
        doc.doc_id = meta.get("doc_id") or _stable_id(doc.text, source_path)
        normalized.append(doc)

    return normalized


class BaseSource(ABC):
    """所有导入源的基类。"""

    source_type: str = "base"

    @abstractmethod
    def load(self) -> list[Document]:
        """读取并返回规范化后的 Document 列表。"""
        raise NotImplementedError

    def load_normalized(self) -> list[Document]:
        return normalize_documents(self.load(), self.source_type)


class LocalPathSource(BaseSource):
    """本地文件或文件夹（PDF / Word / Markdown / TXT 等）。"""

    source_type = "local"

    def __init__(self, paths: list[Path | str], recursive: bool = True) -> None:
        self.paths = [Path(p) for p in paths]
        self.recursive = recursive

    def load(self) -> list[Document]:
        from llama_index.core import SimpleDirectoryReader

        files: list[str] = []
        for p in self.paths:
            if p.is_dir():
                reader = SimpleDirectoryReader(input_dir=str(p), recursive=self.recursive)
                files.extend(str(f) for f in reader.input_files)
            elif p.is_file():
                files.append(str(p))
            else:
                raise FileNotFoundError(f"路径不存在: {p}")

        if not files:
            return []

        reader = SimpleDirectoryReader(input_files=files)
        return reader.load_data()
