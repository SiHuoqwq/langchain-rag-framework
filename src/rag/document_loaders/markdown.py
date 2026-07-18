"""Markdown document loader."""

from langchain_community.document_loaders import TextLoader
from langchain_core.document_loaders import BaseLoader

from rag.document_loaders.base import BaseDocumentLoader


class MarkdownDocumentLoader(BaseDocumentLoader):
    """Load Markdown source as raw text without splitting or rendering it."""

    supported_extensions = frozenset({".md", ".markdown"})
    file_type = "markdown"

    def _create_langchain_loader(self) -> BaseLoader:
        return TextLoader(
            file_path=self.file_path,
            encoding="utf-8",
            autodetect_encoding=True,
        )

