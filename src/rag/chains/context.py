"""Deterministic, bounded formatting of retrieved Documents for a prompt."""

from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document

from rag.config.settings import RagSettings, get_rag_settings


@dataclass(frozen=True, slots=True)
class FormattedContext:
    """Formatted Context plus the exact Documents that were included."""

    text: str = field(repr=False)
    used_documents: list[Document] = field(repr=False)
    omitted_document_count: int


def format_context(
    documents: list[Document],
    *,
    max_context_chars: int | None = None,
    settings: RagSettings | None = None,
) -> FormattedContext:
    """Format complete Chunks until the character budget is exhausted.

    A Chunk is never cut in the middle. Once the next complete Chunk would
    exceed the budget, formatting stops and all remaining Documents are marked
    omitted. The original Documents and their Metadata are never modified.
    """

    if not isinstance(documents, list):
        raise TypeError("documents must be a list[Document].")
    for index, document in enumerate(documents):
        if not isinstance(document, Document):
            raise TypeError(f"documents[{index}] must be a LangChain Document.")

    if settings is not None and not isinstance(settings, RagSettings):
        raise TypeError("settings must be a RagSettings instance.")
    budget = _validate_context_budget(
        settings.rag_max_context_chars
        if max_context_chars is None
        and settings is not None
        else (
            get_rag_settings().rag_max_context_chars
            if max_context_chars is None
            else max_context_chars
        )
    )

    blocks: list[str] = []
    used_documents: list[Document] = []
    for document in documents:
        block = _format_document_block(document, len(used_documents) + 1)
        separator = "\n\n" if blocks else ""
        if len("".join(blocks)) + len(separator) + len(block) > budget:
            break
        blocks.append(separator + block)
        used_documents.append(document)

    return FormattedContext(
        text="".join(blocks),
        used_documents=used_documents,
        omitted_document_count=len(documents) - len(used_documents),
    )


def _format_document_block(document: Document, source_number: int) -> str:
    metadata = document.metadata
    lines = [
        f"[S{source_number}]",
        f"source: {_display_source(metadata.get('source'))}",
    ]
    if metadata.get("page") is not None:
        lines.append(f"page: {metadata['page']}")
    if metadata.get("chunk_index") is not None:
        lines.append(f"chunk_index: {metadata['chunk_index']}")
    lines.extend(
        [
            "content:",
            document.page_content,
        ]
    )
    return "\n".join(lines)


def _display_source(source: Any) -> str:
    """Return a filename-like label without exposing a full local path."""

    if source is None:
        return "<unknown>"
    raw = str(source).strip()
    if not raw:
        return "<unknown>"
    normalized = raw.replace("\\", "/").rstrip("/")
    label = normalized.rsplit("/", 1)[-1]
    return label or "<unknown>"


def _validate_context_budget(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("RAG_MAX_CONTEXT_CHARS must be a positive integer.")
    return value


__all__ = ["FormattedContext", "format_context"]
