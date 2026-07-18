"""Plain-text document loader."""

from langchain_community.document_loaders import TextLoader
from langchain_core.document_loaders import BaseLoader

from rag.document_loaders.base import BaseDocumentLoader


class TextDocumentLoader(BaseDocumentLoader):
    """Load a TXT file without splitting its content."""

    supported_extensions = frozenset({".txt"})
    file_type = "txt"

    def _create_langchain_loader(self) -> BaseLoader:
        # UTF-8 优先；遇到其他编码时由 TextLoader 尝试自动检测。
        return TextLoader(
            file_path=self.file_path,
            encoding="utf-8",
            autodetect_encoding=True,
        )

