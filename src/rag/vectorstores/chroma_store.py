"""Persistent Chroma VectorStore with validation and traceable IDs."""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime
import math
from pathlib import Path
import tempfile
from typing import Any

from chromadb.config import Settings as ChromaClientSettings
from chromadb.api.types import validate_where
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.config.settings import (
    DEFAULT_CHROMA_DISTANCE_FUNCTION,
    VectorStoreSettings,
    get_vector_store_settings,
    resolve_chroma_persist_directory,
)
from rag.embeddings import validate_embedding_inputs
from rag.vectorstores.ids import generate_chunk_id


COLLECTION_METADATA_KEYS = (
    "embedding_provider",
    "embedding_model_name",
    "embedding_dimension",
    "distance_function",
    "hnsw:space",
)
DIMENSION_PROBE_TEXT = "RAG embedding dimension probe"

ChromaMetadataValue = str | int | float | bool


class ChromaStoreError(RuntimeError):
    """Base exception for Chroma VectorStore operations."""


class ChromaStoreInitializationError(ChromaStoreError):
    """Raised when a persistent Chroma instance cannot be initialized."""


class ChromaStoreWriteError(ChromaStoreError):
    """Raised when validated data cannot be embedded or upserted."""


class ChromaStoreClosedError(ChromaStoreError):
    """Raised when an operation is attempted after closing the store."""


class EmbeddingModelMismatchError(ValueError):
    """Raised when the current Embedding configuration is incompatible."""


class MetadataSanitizationError(ValueError):
    """Raised for Metadata values unsupported by embedded Chroma."""


class DuplicateChunkIdError(ValueError):
    """Raised for conflicting Documents with the same deterministic ID."""


@dataclass(frozen=True, slots=True)
class VectorStoreWriteResult:
    """Summary of one deterministic Chroma upsert operation."""

    attempted_count: int
    written_count: int
    ids: list[str]


class ChromaStore:
    """Own and operate one local persistent LangChain Chroma instance."""

    def __init__(
        self,
        *,
        vectorstore: Chroma,
        embedding_model: Embeddings,
        persist_directory: Path,
        collection_name: str,
        embedding_dimension: int,
    ) -> None:
        self._vectorstore: Chroma | None = vectorstore
        self._embedding_model = embedding_model
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding_dimension = embedding_dimension

    @property
    def vectorstore(self) -> Chroma:
        """Expose the LangChain VectorStore for the future Retriever layer."""

        return self._require_open()

    @property
    def collection_metadata(self) -> dict[str, Any]:
        metadata = self._require_open()._collection.metadata or {}
        return dict(metadata)

    def add_documents(
        self,
        documents: list[Document],
    ) -> VectorStoreWriteResult:
        """Validate, embed, and deterministically upsert Chunk Documents."""

        return self.add_validated_documents(documents)

    def add_validated_documents(
        self,
        documents: list[Document],
    ) -> VectorStoreWriteResult:
        """Fail on unsafe inputs before any Chroma write or model truncation."""

        vectorstore = self._require_open()
        if not documents:
            raise ValueError("documents must contain at least one Document.")

        prepared_by_id: dict[str, Document] = {}
        ordered_ids: list[str] = []
        for index, document in enumerate(documents):
            if not isinstance(document, Document):
                raise TypeError(f"documents[{index}] must be a Document.")
            if not document.page_content.strip():
                raise ValueError(
                    f"documents[{index}] has empty or whitespace-only content."
                )

            chunk_id = generate_chunk_id(document)
            sanitized_metadata = sanitize_metadata(document.metadata)
            prepared_document = Document(
                page_content=document.page_content,
                metadata=sanitized_metadata,
            )
            existing = prepared_by_id.get(chunk_id)
            if existing is not None:
                if (
                    existing.page_content != prepared_document.page_content
                    or existing.metadata != prepared_document.metadata
                ):
                    raise DuplicateChunkIdError(
                        "Conflicting Documents generated the same deterministic "
                        f"Chunk ID '{chunk_id}'."
                    )
                continue
            prepared_by_id[chunk_id] = prepared_document
            ordered_ids.append(chunk_id)

        prepared_documents = [prepared_by_id[chunk_id] for chunk_id in ordered_ids]
        validate_embedding_inputs(prepared_documents, self._embedding_model)

        texts = [document.page_content for document in prepared_documents]
        try:
            embeddings = self._embedding_model.embed_documents(texts)
        except Exception as exc:
            raise ChromaStoreWriteError(
                "Embedding failed before writing Documents to Chroma."
            ) from exc
        normalized_embeddings = _validate_embedding_vectors(
            embeddings,
            expected_count=len(prepared_documents),
            expected_dimension=self.embedding_dimension,
        )

        try:
            vectorstore._collection.upsert(
                ids=ordered_ids,
                documents=texts,
                metadatas=[
                    document.metadata for document in prepared_documents
                ],
                embeddings=normalized_embeddings,
            )
        except Exception as exc:
            raise ChromaStoreWriteError(
                f"Chroma upsert failed for Collection '{self.collection_name}'."
            ) from exc

        return VectorStoreWriteResult(
            attempted_count=len(documents),
            written_count=len(prepared_documents),
            ids=ordered_ids,
        )

    def delete(self, ids: list[str]) -> None:
        """Delete persisted Chunks by deterministic ID."""

        vectorstore = self._require_open()
        normalized_ids = _validate_delete_ids(ids)
        try:
            vectorstore._collection.delete(ids=normalized_ids)
        except Exception as exc:
            raise ChromaStoreError(
                f"Failed to delete IDs from Collection '{self.collection_name}'."
            ) from exc

    def count(self) -> int:
        """Return the number of persisted records in the Collection."""

        return self._require_open()._collection.count()

    def get_ids_by_filter(self, metadata_filter: dict[str, Any]) -> list[str]:
        """Return IDs matching a validated Chroma Metadata Filter.

        The raw Chroma Collection remains private to this wrapper; callers such
        as Service layers use this public method instead of touching
        ``_collection`` directly.
        """

        normalized_filter = _normalize_metadata_filter(metadata_filter)
        try:
            result = self._require_open()._collection.get(
                where=normalized_filter,
                include=["metadatas"],
            )
        except Exception as exc:
            raise ChromaStoreError(
                f"Failed to query IDs in Collection '{self.collection_name}'."
            ) from exc
        return [str(chunk_id) for chunk_id in result.get("ids", [])]

    def get_documents_by_filter(
        self,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Return persisted text and Metadata without exposing Chroma internals."""

        normalized_filter = (
            _normalize_metadata_filter(metadata_filter)
            if metadata_filter is not None
            else None
        )
        try:
            collection = self._require_open()._collection
            if normalized_filter is None:
                result = collection.get(include=["documents", "metadatas"])
            else:
                result = collection.get(
                    where=normalized_filter,
                    include=["documents", "metadatas"],
                )
        except Exception as exc:
            raise ChromaStoreError(
                "Failed to query persisted Documents in Collection "
                f"'{self.collection_name}'."
            ) from exc

        contents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        if len(contents) != len(metadatas):
            raise ChromaStoreError(
                "Chroma returned inconsistent Document and Metadata counts."
            )
        documents: list[Document] = []
        for index, (content, metadata) in enumerate(
            zip(contents, metadatas, strict=True)
        ):
            if not isinstance(content, str) or not isinstance(metadata, dict):
                raise ChromaStoreError(
                    f"Chroma returned an invalid persisted record at index {index}."
                )
            documents.append(
                Document(
                    page_content=content,
                    metadata=deepcopy(metadata),
                )
            )
        return documents

    def delete_by_filter(self, metadata_filter: dict[str, Any]) -> list[str]:
        """Delete and return IDs matching a validated Metadata Filter."""

        matching_ids = self.get_ids_by_filter(metadata_filter)
        if matching_ids:
            self.delete(matching_ids)
        return matching_ids

    def similarity_search(self, query: str, *, k: int = 4) -> list[Document]:
        """Delegate direct search for smoke tests and future Retriever reuse."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer.")
        return self._require_open().similarity_search(query, k=k)

    def close(self) -> None:
        """Release the embedded Chroma system owned by this wrapper.

        ChromaDB 0.5.23 exposes no public close method. Its embedded System stop
        hook is used here so Windows releases persistence files before a store
        is reopened or a temporary test directory is removed.
        """

        vectorstore = self._vectorstore
        if vectorstore is None:
            return
        self._vectorstore = None
        _shutdown_embedded_chroma(vectorstore)

    def __enter__(self) -> "ChromaStore":
        self._require_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        del exc_type, exc_value, traceback
        self.close()

    def _require_open(self) -> Chroma:
        if self._vectorstore is None:
            raise ChromaStoreClosedError("ChromaStore is already closed.")
        return self._vectorstore


def create_chroma_store(
    embedding_model: Embeddings,
    settings: VectorStoreSettings | None = None,
    *,
    collection_name: str | None = None,
    persist_directory: str | Path | None = None,
    distance_function: str | None = None,
) -> ChromaStore:
    """Create or load a compatible persistent Chroma Collection lazily."""

    if embedding_model is None:
        raise TypeError("embedding_model must be provided by Dependency Injection.")
    if settings is not None and not isinstance(settings, VectorStoreSettings):
        raise TypeError("settings must be a VectorStoreSettings instance.")
    resolved_settings = settings or get_vector_store_settings()
    resolved_collection_name = _resolve_collection_name(
        resolved_settings.chroma_collection_name
        if collection_name is None
        else collection_name
    )
    resolved_persist_directory = (
        resolved_settings.chroma_persist_directory
        if persist_directory is None
        else resolve_chroma_persist_directory(persist_directory)
    )
    resolved_distance_function = _resolve_distance_function(
        resolved_settings.chroma_distance_function
        if distance_function is None
        else distance_function
    )

    _validate_embedding_model_name(
        embedding_model,
        configured_name=resolved_settings.embedding_model_name,
    )
    embedding_dimension = _probe_embedding_dimension(embedding_model)
    expected_collection_metadata = {
        "embedding_provider": resolved_settings.embedding_provider,
        "embedding_model_name": resolved_settings.embedding_model_name,
        "embedding_dimension": embedding_dimension,
        "distance_function": resolved_distance_function,
        "hnsw:space": resolved_distance_function,
    }

    _ensure_writable_directory(resolved_persist_directory)
    try:
        vectorstore = Chroma(
            collection_name=resolved_collection_name,
            embedding_function=embedding_model,
            persist_directory=str(resolved_persist_directory),
            client_settings=ChromaClientSettings(anonymized_telemetry=False),
            collection_metadata=expected_collection_metadata,
        )
    except Exception as exc:
        raise ChromaStoreInitializationError(
            "Failed to initialize persistent Chroma Collection "
            f"'{resolved_collection_name}' at '{resolved_persist_directory}'."
        ) from exc

    try:
        _validate_collection_metadata(
            actual=vectorstore._collection.metadata or {},
            expected=expected_collection_metadata,
        )
    except Exception:
        _shutdown_embedded_chroma(vectorstore)
        raise

    return ChromaStore(
        vectorstore=vectorstore,
        embedding_model=embedding_model,
        persist_directory=resolved_persist_directory,
        collection_name=resolved_collection_name,
        embedding_dimension=embedding_dimension,
    )


def sanitize_metadata(
    metadata: dict[str, Any],
) -> dict[str, ChromaMetadataValue]:
    """Copy Metadata into Chroma-safe scalar values using explicit rules."""

    sanitized: dict[str, ChromaMetadataValue] = {}
    for field_name, value in metadata.items():
        if not isinstance(field_name, str):
            raise MetadataSanitizationError(
                f"Metadata field name {field_name!r} must be a string."
            )
        if value is None:
            continue
        if isinstance(value, Path):
            sanitized[field_name] = str(value)
        elif isinstance(value, (datetime, date)):
            sanitized[field_name] = value.isoformat()
        elif isinstance(value, bool):
            sanitized[field_name] = value
        elif isinstance(value, (str, int)):
            sanitized[field_name] = value
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise MetadataSanitizationError(
                    f"Metadata field '{field_name}' must contain a finite float."
                )
            sanitized[field_name] = value
        else:
            raise MetadataSanitizationError(
                f"Metadata field '{field_name}' has unsupported type "
                f"'{type(value).__name__}'. Chroma accepts scalar values; "
                "dict and list values must be normalized explicitly upstream."
            )
    return sanitized


def _normalize_metadata_filter(metadata_filter: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata_filter, dict):
        raise TypeError("metadata_filter must be a Chroma filter dictionary.")
    try:
        validate_where(metadata_filter)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Chroma metadata_filter: {exc}") from exc
    return deepcopy(metadata_filter)


def _resolve_collection_name(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("CHROMA_COLLECTION_NAME must be a string.")
    normalized = value.strip()
    if not normalized:
        raise ValueError("CHROMA_COLLECTION_NAME must not be empty.")
    return normalized


def _resolve_distance_function(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("CHROMA_DISTANCE_FUNCTION must be a string.")
    normalized = value.strip().lower()
    if normalized != DEFAULT_CHROMA_DISTANCE_FUNCTION:
        raise ValueError(
            "CHROMA_DISTANCE_FUNCTION currently supports only 'cosine'."
        )
    return normalized


def _ensure_writable_directory(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
        if not path.is_dir():
            raise NotADirectoryError(str(path))
        with tempfile.NamedTemporaryFile(
            dir=path,
            prefix=".rag-chroma-write-check-",
            delete=True,
        ):
            pass
    except OSError as exc:
        raise ChromaStoreInitializationError(
            f"Chroma persistence directory is not writable: '{path}'."
        ) from exc


def _validate_embedding_model_name(
    embedding_model: Embeddings,
    *,
    configured_name: str,
) -> None:
    actual_name = getattr(embedding_model, "model_name", None)
    if actual_name is not None and str(actual_name) != configured_name:
        raise EmbeddingModelMismatchError(
            "Embedding model mismatch before Chroma initialization: "
            f"current model reports {str(actual_name)!r}, while Settings "
            f"configure {configured_name!r}."
        )


def _probe_embedding_dimension(embedding_model: Embeddings) -> int:
    try:
        raw_vector = embedding_model.embed_query(DIMENSION_PROBE_TEXT)
    except Exception as exc:
        raise ChromaStoreInitializationError(
            "Failed to probe the current Embedding model dimension."
        ) from exc
    try:
        vector = _normalize_vector(
            raw_vector,
            context="Embedding dimension probe",
        )
    except ChromaStoreError as exc:
        raise ChromaStoreInitializationError(
            "Embedding dimension probe returned an invalid vector."
        ) from exc
    if not vector:
        raise ChromaStoreInitializationError(
            "Embedding dimension probe returned an empty vector."
        )
    return len(vector)


def _validate_embedding_vectors(
    embeddings: Sequence[Sequence[float]],
    *,
    expected_count: int,
    expected_dimension: int,
) -> list[list[float]]:
    if len(embeddings) != expected_count:
        raise ChromaStoreWriteError(
            "Embedding model returned an unexpected vector count: "
            f"current={len(embeddings)}, expected={expected_count}."
        )

    normalized: list[list[float]] = []
    for index, embedding in enumerate(embeddings):
        try:
            vector = _normalize_vector(
                embedding,
                context=f"Embedding vector {index}",
            )
        except ChromaStoreError as exc:
            raise ChromaStoreWriteError(
                f"Embedding vector {index} is invalid for Chroma upsert."
            ) from exc
        if len(vector) != expected_dimension:
            raise ChromaStoreWriteError(
                "Embedding dimension mismatch before Chroma upsert: "
                f"vector_index={index}, current={len(vector)}, "
                f"expected={expected_dimension}."
            )
        normalized.append(vector)
    return normalized


def _normalize_vector(vector: Any, *, context: str) -> list[float]:
    if isinstance(vector, (str, bytes)):
        raise ChromaStoreError(f"{context} must be a numeric vector.")
    try:
        values = list(vector)
    except TypeError as exc:
        raise ChromaStoreError(f"{context} must be an iterable numeric vector.") from exc

    normalized: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ChromaStoreError(
                f"{context} contains a non-numeric value at index {index}."
            )
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ChromaStoreError(
                f"{context} contains NaN or Infinity at index {index}."
            )
        normalized.append(numeric_value)
    return normalized


def _validate_collection_metadata(
    *,
    actual: dict[str, Any],
    expected: dict[str, ChromaMetadataValue],
) -> None:
    mismatches: list[str] = []
    for key in COLLECTION_METADATA_KEYS:
        actual_value = actual.get(key, "<missing>")
        expected_value = expected[key]
        if actual_value != expected_value:
            mismatches.append(
                f"{key}: current={expected_value!r}, "
                f"collection={actual_value!r}"
            )
    if mismatches:
        raise EmbeddingModelMismatchError(
            "Existing Chroma Collection is incompatible with the current "
            "Embedding configuration: "
            + "; ".join(mismatches)
            + ". Use a different Collection name or the original model settings."
        )


def _validate_delete_ids(ids: list[str]) -> list[str]:
    if not ids:
        raise ValueError("ids must contain at least one deterministic Chunk ID.")
    normalized: list[str] = []
    seen: set[str] = set()
    for index, chunk_id in enumerate(ids):
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"ids[{index}] must be a non-empty string.")
        if chunk_id not in seen:
            normalized.append(chunk_id)
            seen.add(chunk_id)
    return normalized


def _shutdown_embedded_chroma(vectorstore: Chroma) -> None:
    client = getattr(vectorstore, "_client", None)
    if client is None:
        return
    system = getattr(client, "_system", None)
    stop = getattr(system, "stop", None)
    if callable(stop):
        stop()
    clear_cache = getattr(client, "clear_system_cache", None)
    if callable(clear_cache):
        clear_cache()
