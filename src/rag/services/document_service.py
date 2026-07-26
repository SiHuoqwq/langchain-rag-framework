"""Logical document listing and path-safe deletion over persisted Chunks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from langchain_core.documents import Document


class DocumentServiceError(RuntimeError):
    """Base error for logical document lifecycle operations."""


class DocumentNotFoundError(DocumentServiceError):
    """Raised when no persisted Chunk matches a logical document."""


class InvalidDocumentKeyError(ValueError):
    """Raised when a document key is not a safe uploads-relative key."""


@dataclass(frozen=True, slots=True)
class LogicalDocument:
    document_key: str
    original_filename: str
    file_type: str
    file_size: int | None
    chunk_count: int
    created_at: str
    updated_at: str
    status: str


@dataclass(frozen=True, slots=True)
class DocumentDeleteResult:
    document_key: str
    deleted_chunk_count: int
    deleted_file_count: int


class DocumentService:
    """Manage logical documents without exposing raw Chroma internals."""

    def __init__(
        self,
        *,
        vector_store: Any,
        upload_directory: str | Path,
    ) -> None:
        if not callable(
            getattr(vector_store, "get_documents_by_filter", None)
        ):
            raise TypeError(
                "vector_store must provide get_documents_by_filter()."
            )
        if not callable(getattr(vector_store, "delete_by_filter", None)):
            raise TypeError("vector_store must provide delete_by_filter().")
        self.vector_store = vector_store
        self.upload_directory = Path(upload_directory).expanduser().resolve()

    def list_documents(self) -> list[LogicalDocument]:
        chunks = self.vector_store.get_documents_by_filter()
        grouped: dict[str, list[Document]] = {}
        for chunk in chunks:
            if not isinstance(chunk, Document):
                raise DocumentServiceError(
                    "VectorStore returned an invalid persisted document."
                )
            raw_key = chunk.metadata.get("document_key")
            if raw_key is None:
                continue
            key = str(raw_key).strip()
            if not key:
                continue
            grouped.setdefault(key, []).append(chunk)

        documents = [
            self._summarize(document_key, document_chunks)
            for document_key, document_chunks in grouped.items()
        ]
        return sorted(documents, key=lambda item: item.document_key)

    def get_document(self, document_key: str) -> LogicalDocument:
        normalized_key = validate_document_key(document_key)
        chunks = self.vector_store.get_documents_by_filter(
            {"document_key": normalized_key}
        )
        if not chunks:
            raise DocumentNotFoundError(
                f"Document {normalized_key!r} does not exist."
            )
        return self._summarize(normalized_key, chunks)

    def delete_document(self, document_key: str) -> DocumentDeleteResult:
        normalized_key = validate_document_key(document_key)
        chunks = self.vector_store.get_documents_by_filter(
            {"document_key": normalized_key}
        )
        if not chunks:
            raise DocumentNotFoundError(
                f"Document {normalized_key!r} does not exist."
            )

        safe_sources = self.safe_source_paths(chunks)
        deleted_ids = self.vector_store.delete_by_filter(
            {"document_key": normalized_key}
        )
        deleted_file_count = 0
        for source_path in safe_sources:
            if source_path.is_file():
                source_path.unlink()
                deleted_file_count += 1
        return DocumentDeleteResult(
            document_key=normalized_key,
            deleted_chunk_count=len(deleted_ids),
            deleted_file_count=deleted_file_count,
        )

    def safe_source_paths(self, chunks: list[Document]) -> set[Path]:
        """Return existing or missing source paths confined to the upload root."""

        safe_paths: set[Path] = set()
        for chunk in chunks:
            source = chunk.metadata.get("source")
            if source is None:
                continue
            try:
                path = Path(str(source)).expanduser().resolve()
                path.relative_to(self.upload_directory)
            except (OSError, ValueError):
                continue
            if path != self.upload_directory:
                safe_paths.add(path)
        return safe_paths

    def _summarize(
        self,
        document_key: str,
        chunks: list[Document],
    ) -> LogicalDocument:
        first = chunks[0].metadata
        filename = _metadata_text(first.get("original_filename"))
        if filename is None:
            filename = PurePosixPath(document_key).name or "unknown"
        file_type = _metadata_text(first.get("file_type")) or _file_type(filename)
        source_path = next(iter(self.safe_source_paths(chunks)), None)
        file_size = _metadata_nonnegative_int(first.get("file_size"))
        if file_size is None and source_path is not None and source_path.is_file():
            file_size = source_path.stat().st_size

        fallback_created, fallback_updated = _file_timestamps(source_path)
        return LogicalDocument(
            document_key=document_key,
            original_filename=filename,
            file_type=file_type,
            file_size=file_size,
            chunk_count=len(chunks),
            created_at=(
                _metadata_text(first.get("created_at")) or fallback_created
            ),
            updated_at=(
                _metadata_text(first.get("updated_at")) or fallback_updated
            ),
            status=_metadata_text(first.get("status")) or "ready",
        )


def validate_document_key(document_key: object) -> str:
    if not isinstance(document_key, str):
        raise InvalidDocumentKeyError("document_key must be a string.")
    normalized = document_key.strip()
    if (
        not normalized
        or "\\" in normalized
        or normalized.startswith("/")
        or normalized.endswith("/")
    ):
        raise InvalidDocumentKeyError("document_key is not a safe upload key.")
    parts = PurePosixPath(normalized).parts
    if (
        len(parts) != 2
        or parts[0] != "uploads"
        or parts[1] in {"", ".", ".."}
        or PurePosixPath(parts[1]).name != parts[1]
    ):
        raise InvalidDocumentKeyError("document_key is not a safe upload key.")
    return normalized


def _metadata_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def _metadata_nonnegative_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _file_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    return {
        ".md": "markdown",
        ".markdown": "markdown",
        ".pdf": "pdf",
        ".txt": "txt",
    }.get(suffix, "unknown")


def _file_timestamps(path: Path | None) -> tuple[str, str]:
    if path is not None and path.is_file():
        stat = path.stat()
        return (
            datetime.fromtimestamp(stat.st_ctime, tz=timezone.utc).isoformat(),
            datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        )
    now = datetime.now(timezone.utc).isoformat()
    return now, now


__all__ = [
    "DocumentDeleteResult",
    "DocumentNotFoundError",
    "DocumentService",
    "DocumentServiceError",
    "InvalidDocumentKeyError",
    "LogicalDocument",
    "validate_document_key",
]
