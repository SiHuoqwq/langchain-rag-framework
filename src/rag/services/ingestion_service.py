"""Document ingestion orchestration with safe replace-existing semantics."""

from copy import deepcopy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.config.settings import TextSplitterSettings
from rag.document_loaders import load_documents
from rag.embeddings import validate_embedding_inputs
from rag.preprocessing import preprocess_documents
from rag.services.models import IngestionResult, IngestionStatus
from rag.text_splitters import split_documents


class IngestionServiceError(RuntimeError):
    """Raised when a file cannot be safely ingested."""


class IngestionService:
    """Orchestrate Loader → Preprocessing → Splitter → Validation → VectorStore."""

    def __init__(
        self,
        *,
        embedding_model: Embeddings,
        vector_store: Any,
        settings: TextSplitterSettings,
    ) -> None:
        if embedding_model is None:
            raise TypeError("embedding_model must be injected into IngestionService.")
        if vector_store is None:
            raise TypeError("vector_store must be injected into IngestionService.")
        if not callable(getattr(vector_store, "add_validated_documents", None)):
            raise TypeError("vector_store must provide add_validated_documents().")
        if not callable(getattr(vector_store, "get_ids_by_filter", None)):
            raise TypeError("vector_store must provide get_ids_by_filter().")
        if not callable(getattr(vector_store, "delete", None)):
            raise TypeError("vector_store must provide delete().")
        if not isinstance(settings, TextSplitterSettings):
            raise TypeError("settings must be a TextSplitterSettings instance.")

        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.settings = settings

    def ingest_file(
        self,
        file_path: str | Path,
        document_key: str | None = None,
        replace_existing: bool = True,
        document_metadata: Mapping[str, Any] | None = None,
    ) -> IngestionResult:
        """Ingest one file and replace stale Chunks only after a successful write."""

        normalized_path = _normalize_file_path(file_path)
        normalized_key = _normalize_document_key(document_key, normalized_path)
        if not isinstance(replace_existing, bool):
            raise TypeError("replace_existing must be a boolean.")
        normalized_metadata = _normalize_document_metadata(document_metadata)

        try:
            old_ids = (
                self.vector_store.get_ids_by_filter(
                    {"document_key": normalized_key}
                )
                if replace_existing
                else []
            )
            documents = load_documents(normalized_path)
            preprocessing_result = preprocess_documents(documents)
            if not preprocessing_result.accepted_documents:
                return IngestionResult(
                    file_path=str(normalized_path),
                    document_key=normalized_key,
                    loaded_document_count=len(documents),
                    accepted_document_count=0,
                    rejected_documents=preprocessing_result.rejected_documents,
                    chunk_count=0,
                    written_count=0,
                    stale_deleted_count=0,
                    ids=[],
                    status=IngestionStatus.REJECTED.value,
                    error="All loaded Documents were rejected; existing data was preserved.",
                )
            chunks = split_documents(
                preprocessing_result.accepted_documents,
                settings=self.settings,
            )
            chunks = _add_document_metadata(
                chunks,
                normalized_key,
                normalized_metadata,
            )

            if not chunks:
                return IngestionResult(
                    file_path=str(normalized_path),
                    document_key=normalized_key,
                    loaded_document_count=len(documents),
                    accepted_document_count=len(
                        preprocessing_result.accepted_documents
                    ),
                    rejected_documents=preprocessing_result.rejected_documents,
                    chunk_count=0,
                    written_count=0,
                    stale_deleted_count=0,
                    ids=[],
                    status=IngestionStatus.REJECTED.value,
                    error="No valid Chunk was produced; existing data was preserved.",
                )

            # Explicitly validate before VectorStore. The VectorStore repeats its
            # own guard, ensuring oversized Chunks cannot reach Embedding/Chroma.
            validate_embedding_inputs(chunks, self.embedding_model)
            write_result = self.vector_store.add_validated_documents(chunks)
            new_ids = list(write_result.ids)
            stale_ids = (
                [chunk_id for chunk_id in old_ids if chunk_id not in set(new_ids)]
                if replace_existing
                else []
            )
            if stale_ids:
                try:
                    self.vector_store.delete(stale_ids)
                except Exception as exc:
                    raise IngestionServiceError(
                        "New Chunks were written, but stale Chunk deletion failed "
                        f"for document_key={normalized_key!r}."
                    ) from exc

            status = (
                IngestionStatus.PARTIAL_SUCCESS.value
                if preprocessing_result.rejected_documents
                else IngestionStatus.SUCCESS.value
            )
            return IngestionResult(
                file_path=str(normalized_path),
                document_key=normalized_key,
                loaded_document_count=len(documents),
                accepted_document_count=len(
                    preprocessing_result.accepted_documents
                ),
                rejected_documents=preprocessing_result.rejected_documents,
                chunk_count=len(chunks),
                written_count=write_result.written_count,
                stale_deleted_count=len(stale_ids),
                ids=new_ids,
                status=status,
            )
        except IngestionServiceError:
            raise
        except Exception as exc:
            raise IngestionServiceError(
                "Failed to ingest file "
                f"'{normalized_path}' with document_key={normalized_key!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def ingest_files(
        self,
        file_paths: list[str | Path],
        continue_on_error: bool = True,
    ) -> list[IngestionResult]:
        """Ingest files sequentially, optionally continuing after one failure."""

        if not isinstance(file_paths, list):
            raise TypeError("file_paths must be a list of paths.")
        if not isinstance(continue_on_error, bool):
            raise TypeError("continue_on_error must be a boolean.")

        results: list[IngestionResult] = []
        for file_path in file_paths:
            try:
                results.append(self.ingest_file(file_path))
            except Exception as exc:
                if not continue_on_error:
                    raise
                normalized_path = _safe_file_path_string(file_path)
                results.append(
                    IngestionResult(
                        file_path=normalized_path,
                        document_key=normalized_path,
                        loaded_document_count=0,
                        accepted_document_count=0,
                        rejected_documents=[],
                        chunk_count=0,
                        written_count=0,
                        stale_deleted_count=0,
                        ids=[],
                        status=IngestionStatus.FAILED.value,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
        return results


def _add_document_metadata(
    chunks: list[Document],
    document_key: str,
    document_metadata: dict[str, Any],
) -> list[Document]:
    return [
        Document(
            page_content=chunk.page_content,
            metadata={
                **deepcopy(chunk.metadata),
                **deepcopy(document_metadata),
                "document_key": document_key,
            },
        )
        for chunk in chunks
    ]


def _normalize_document_metadata(
    metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise TypeError("document_metadata must be a mapping or None.")
    normalized = dict(metadata)
    if "document_key" in normalized:
        raise ValueError(
            "document_metadata must not override the normalized document_key."
        )
    return deepcopy(normalized)


def _normalize_file_path(file_path: str | Path) -> Path:
    if not isinstance(file_path, (str, Path)):
        raise TypeError("file_path must be a string or Path.")
    normalized = Path(file_path).expanduser().resolve()
    return normalized


def _safe_file_path_string(file_path: object) -> str:
    try:
        return str(_normalize_file_path(file_path))
    except Exception:
        return str(file_path)


def _normalize_document_key(
    document_key: str | None,
    normalized_path: Path,
) -> str:
    if document_key is None:
        return str(normalized_path)
    if not isinstance(document_key, str):
        raise TypeError("document_key must be a non-empty string or None.")
    normalized = document_key.strip()
    if not normalized:
        raise ValueError("document_key must not be empty.")
    return normalized


__all__ = ["IngestionService", "IngestionServiceError"]
