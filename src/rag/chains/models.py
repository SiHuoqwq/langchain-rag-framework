"""Structured outputs for the RAG Chain and source attribution."""

from dataclasses import dataclass, field

from langchain_core.documents import Document


@dataclass(frozen=True, slots=True)
class RagSource:
    """One source actually included in the prompt Context."""

    source_id: str
    source: str | None
    document_key: str | None
    page: int | None
    chunk_index: int | None
    start_index: int | None
    score: float | None


@dataclass(frozen=True, slots=True)
class RagResult:
    """The application-level answer and provenance returned by the chain."""

    question: str = field(repr=False)
    answer: str = field(repr=False)
    sources: list[RagSource]
    retrieved_documents: list[Document] = field(repr=False)
    used_documents: list[Document] = field(repr=False)
    retrieval_count: int
    refused_due_to_no_context: bool


__all__ = ["RagResult", "RagSource"]
