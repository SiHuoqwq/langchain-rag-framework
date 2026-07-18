"""PDF document loader."""

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.document_loaders import BaseLoader

from rag.document_loaders.base import BaseDocumentLoader


class PDFDocumentLoader(BaseDocumentLoader):
    """Load a PDF file as one LangChain Document per page."""

    supported_extensions = frozenset({".pdf"})
    file_type = "pdf"

    def _create_langchain_loader(self) -> BaseLoader:
        return PyPDFLoader(file_path=self.file_path)

