"""Select a document loader from a file extension."""

from pathlib import Path

from langchain_core.documents import Document

from rag.document_loaders.base import BaseDocumentLoader
from rag.document_loaders.markdown import MarkdownDocumentLoader
from rag.document_loaders.pdf import PDFDocumentLoader
from rag.document_loaders.text import TextDocumentLoader


class UnsupportedDocumentTypeError(ValueError):
    """Raised when no document loader is registered for a file extension."""


_LOADER_BY_EXTENSION: dict[str, type[BaseDocumentLoader]] = {
    ".pdf": PDFDocumentLoader,
    ".txt": TextDocumentLoader,
    ".md": MarkdownDocumentLoader,
    ".markdown": MarkdownDocumentLoader,
}


def create_document_loader(file_path: str | Path) -> BaseDocumentLoader:
    """Return the loader registered for ``file_path``."""

    path = Path(file_path)
    extension = path.suffix.lower()
    loader_type = _LOADER_BY_EXTENSION.get(extension)

    if loader_type is None:
        supported = ", ".join(sorted(_LOADER_BY_EXTENSION))
        raise UnsupportedDocumentTypeError(
            f"Unsupported document extension '{extension or '<none>'}'. "
            f"Supported extensions: {supported}."
        )

    return loader_type(path)


def load_documents(file_path: str | Path) -> list[Document]:
    """Load one supported file into a normalized Document list."""

    return create_document_loader(file_path).load()

