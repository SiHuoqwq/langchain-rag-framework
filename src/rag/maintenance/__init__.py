"""Explicit local maintenance operations that are never run at app startup."""

from rag.maintenance.reindex import (
    ReindexSource,
    ReindexSourceConflictError,
    activate_staging_index,
    discover_reindex_sources,
    require_existing_chroma_directory,
)

__all__ = [
    "ReindexSource",
    "ReindexSourceConflictError",
    "activate_staging_index",
    "discover_reindex_sources",
    "require_existing_chroma_directory",
]
