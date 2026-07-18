"""Fail-fast validation for Document inputs before Embedding inference."""

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.embeddings.factory import (
    get_embedding_max_token_length,
    inspect_embedding_input_lengths,
)


@dataclass(frozen=True, slots=True)
class OversizedEmbeddingDocument:
    """Traceability data for one Chunk that exceeds the model Token limit."""

    document: Document
    token_length: int
    max_token_length: int
    source: str
    page: Any | None
    chunk_index: int | None


@dataclass(frozen=True, slots=True)
class EmbeddingInputValidationResult:
    """Structured result of validating a batch of Chunk Documents."""

    valid_documents: list[Document]
    oversized_documents: list[OversizedEmbeddingDocument]
    max_token_length: int
    observed_max_token_length: int


class EmbeddingInputTooLongError(ValueError):
    """Raised before inference when one or more Chunks would be truncated."""

    def __init__(self, result: EmbeddingInputValidationResult) -> None:
        self.result = result
        details = "; ".join(
            _format_oversized_document(document)
            for document in result.oversized_documents
        )
        super().__init__(
            "Embedding input validation failed: one or more Chunks exceed the "
            f"model Token limit. {details}. Reduce text_splitter chunk_size "
            "before calling embed_documents()."
        )


def validate_embedding_inputs(
    documents: list[Document],
    embedding_model: Embeddings,
    *,
    fail_on_oversized: bool = True,
) -> EmbeddingInputValidationResult:
    """Validate Chunk Token lengths without modifying or embedding the inputs.

    The default is fail-fast: oversized Chunks raise
    ``EmbeddingInputTooLongError`` before ``embed_documents`` can be called.
    Set ``fail_on_oversized=False`` only for explicit diagnostics.
    """

    if not isinstance(fail_on_oversized, bool):
        raise TypeError("fail_on_oversized must be a boolean.")

    reports = inspect_embedding_input_lengths(
        [document.page_content for document in documents],
        embedding_model,
    )
    max_token_length = (
        reports[0].max_seq_length
        if reports
        else get_embedding_max_token_length(embedding_model)
    )

    valid_documents: list[Document] = []
    oversized_documents: list[OversizedEmbeddingDocument] = []
    for document, report in zip(documents, reports, strict=True):
        if report.may_be_truncated:
            metadata = document.metadata
            chunk_index = metadata.get("chunk_index")
            oversized_documents.append(
                OversizedEmbeddingDocument(
                    document=document,
                    token_length=report.token_length,
                    max_token_length=report.max_seq_length,
                    source=str(metadata.get("source", "<unknown>")),
                    page=metadata.get("page"),
                    chunk_index=(
                        chunk_index if isinstance(chunk_index, int) else None
                    ),
                )
            )
        else:
            valid_documents.append(document)

    result = EmbeddingInputValidationResult(
        valid_documents=valid_documents,
        oversized_documents=oversized_documents,
        max_token_length=max_token_length,
        observed_max_token_length=max(
            (report.token_length for report in reports),
            default=0,
        ),
    )
    if fail_on_oversized and oversized_documents:
        raise EmbeddingInputTooLongError(result)
    return result


def _format_oversized_document(document: OversizedEmbeddingDocument) -> str:
    location_parts = [f"source={document.source!r}"]
    if document.page is not None:
        location_parts.append(f"page={document.page!r}")
    if document.chunk_index is not None:
        location_parts.append(f"chunk_index={document.chunk_index}")
    location_parts.extend(
        [
            f"actual_tokens={document.token_length}",
            f"max_tokens={document.max_token_length}",
        ]
    )
    return ", ".join(location_parts)
