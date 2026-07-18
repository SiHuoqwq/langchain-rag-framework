"""Persistent VectorStore creation, validation, and deterministic IDs."""

from rag.vectorstores.chroma_store import (
    ChromaStore,
    ChromaStoreClosedError,
    ChromaStoreError,
    ChromaStoreInitializationError,
    ChromaStoreWriteError,
    DuplicateChunkIdError,
    EmbeddingModelMismatchError,
    MetadataSanitizationError,
    VectorStoreWriteResult,
    create_chroma_store,
    sanitize_metadata,
)
from rag.vectorstores.ids import (
    ChunkIdGenerationError,
    generate_chunk_id,
)

__all__ = [
    "ChromaStore",
    "ChromaStoreClosedError",
    "ChromaStoreError",
    "ChromaStoreInitializationError",
    "ChromaStoreWriteError",
    "ChunkIdGenerationError",
    "DuplicateChunkIdError",
    "EmbeddingModelMismatchError",
    "MetadataSanitizationError",
    "VectorStoreWriteResult",
    "create_chroma_store",
    "generate_chunk_id",
    "sanitize_metadata",
]
