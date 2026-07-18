"""Structured retrieval results for diagnostics and later RAG composition."""

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document


@dataclass(frozen=True, slots=True)
class RetrievedDocument:
    """One ranked Document with an explicit, documented score."""

    document: Document
    score: float
    rank: int
    source: str | None
    page: Any | None
    chunk_index: int | None
    start_index: int | None

    @classmethod
    def from_document(
        cls,
        document: Document,
        *,
        score: float,
        rank: int,
    ) -> "RetrievedDocument":
        metadata = document.metadata
        source = metadata.get("source")
        chunk_index = metadata.get("chunk_index")
        start_index = metadata.get("start_index")
        return cls(
            document=document,
            score=score,
            rank=rank,
            source=str(source) if source is not None else None,
            page=metadata.get("page"),
            chunk_index=(
                chunk_index
                if isinstance(chunk_index, int) and not isinstance(chunk_index, bool)
                else None
            ),
            start_index=(
                start_index
                if isinstance(start_index, int) and not isinstance(start_index, bool)
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Ranked result set returned by the score-aware search interface."""

    query: str
    items: list[RetrievedDocument]
    requested_k: int
    returned_count: int
    score_type: str
