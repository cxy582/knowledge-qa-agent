"""网页链接导入源：抓取 URL 正文。"""

from __future__ import annotations

from llama_index.core import Document

from .base import BaseSource, normalize_documents


class WebSource(BaseSource):
    source_type = "web"

    def __init__(self, urls: list[str]) -> None:
        self.urls = urls

    def load(self) -> list[Document]:
        from llama_index.readers.web import SimpleWebPageReader

        documents = SimpleWebPageReader(html_to_text=True).load_data(self.urls)
        for doc, url in zip(documents, self.urls):
            doc.metadata = {**(doc.metadata or {}), "URL": url}
        return normalize_documents(documents, self.source_type)
