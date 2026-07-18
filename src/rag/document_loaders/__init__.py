"""Unified document loaders for supported knowledge-base files."""

from rag.document_loaders.base import BaseDocumentLoader
from rag.document_loaders.factory import (
    UnsupportedDocumentTypeError,
    create_document_loader,
    load_documents,
)

__all__ = [
    "BaseDocumentLoader",
    "UnsupportedDocumentTypeError",
    "create_document_loader",
    "load_documents",
]

