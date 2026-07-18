"""Structured Service Layer results without exposing document bodies in repr."""

from dataclasses import dataclass, field
from enum import Enum

from langchain_core.documents import Document

from rag.preprocessing.models import RejectedDocument


class IngestionStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    REJECTED = "rejected"
    FAILED = "failed"


@dataclass(slots=True)
class IngestionResult:
    """Summary of one file ingestion attempt."""

    file_path: str
    document_key: str
    loaded_document_count: int
    accepted_document_count: int
    rejected_documents: list[RejectedDocument] = field(repr=False)
    chunk_count: int
    written_count: int
    stale_deleted_count: int
    ids: list[str]
    status: str
    error: str | None = field(default=None, repr=False)


__all__ = ["IngestionResult", "IngestionStatus"]
