"""导入层：三类来源统一入口。"""

from __future__ import annotations

from pathlib import Path

from llama_index.core import Document

from .base import LocalPathSource, normalize_documents
from .notes import NotesSource
from .web import WebSource

__all__ = ["ingest", "LocalPathSource", "WebSource", "NotesSource"]


def ingest(
    paths: list[Path | str] | None = None,
    urls: list[str] | None = None,
    notes_folder: Path | str | None = None,
) -> list[Document]:
    """按来源类型导入，返回带来源元数据的 Document 列表。

    Args:
        paths: 本地文件/文件夹路径列表（PDF/Word/MD/TXT）
        urls: 网页 URL 列表
        notes_folder: Obsidian/Notion 导出的 Markdown 文件夹
    """
    documents: list[Document] = []

    if paths:
        documents.extend(LocalPathSource(paths).load_normalized())
    if urls:
        documents.extend(WebSource(urls).load_normalized())
    if notes_folder:
        documents.extend(NotesSource(notes_folder).load_normalized())

    return documents
