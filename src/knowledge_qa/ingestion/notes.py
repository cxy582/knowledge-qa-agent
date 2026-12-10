"""笔记导入源：Obsidian / Notion 导出的 Markdown 文件夹。"""

from __future__ import annotations

from pathlib import Path

from llama_index.core import Document

from .base import BaseSource, normalize_documents


class NotesSource(BaseSource):
    source_type = "note"

    def __init__(self, folder: Path | str) -> None:
        self.folder = Path(folder)

    def load(self) -> list[Document]:
        from llama_index.core import SimpleDirectoryReader

        if not self.folder.is_dir():
            raise NotADirectoryError(f"笔记文件夹不存在: {self.folder}")

        reader = SimpleDirectoryReader(
            input_dir=str(self.folder),
            recursive=True,
            required_exts=[".md", ".markdown", ".txt"],
        )
        documents = reader.load_data()
        for doc in documents:
            meta = dict(doc.metadata or {})
            meta["source_type"] = "note"
            doc.metadata = meta
        return normalize_documents(documents, self.source_type)
