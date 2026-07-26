"""Structured outputs for the RAG Chain and source attribution."""

from dataclasses import dataclass, field
from typing import Literal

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
    retrieval_question: str | None = field(default=None, repr=False)
    contextualization_used: bool = False


@dataclass(frozen=True, slots=True)
class RagStreamEvent:
    """One native streaming event emitted by the RAG Chain."""

    type: Literal["token", "done"]
    content: str | None = field(default=None, repr=False)
    result: RagResult | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.type == "token":
            if not isinstance(self.content, str) or not self.content:
                raise ValueError("A token event requires non-empty content.")
            if self.result is not None:
                raise ValueError("A token event must not contain a final result.")
        elif self.type == "done":
            if not isinstance(self.result, RagResult):
                raise ValueError("A done event requires a RagResult.")
            if self.content is not None:
                raise ValueError("A done event must not contain token content.")
        else:
            raise ValueError("Unsupported RAG stream event type.")


__all__ = ["RagResult", "RagSource", "RagStreamEvent"]
