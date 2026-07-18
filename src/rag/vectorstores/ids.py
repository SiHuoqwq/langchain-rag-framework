"""Deterministic, opaque identifiers for traceable document Chunks."""

import hashlib
import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


REQUIRED_CHUNK_ID_METADATA = ("source", "chunk_index", "start_index")


class ChunkIdGenerationError(ValueError):
    """Raised when a Document lacks stable Chunk identity information."""


def generate_chunk_id(document: Document) -> str:
    """Generate a stable SHA-256 ID without exposing source paths or content."""

    metadata = document.metadata
    missing_fields = [
        field
        for field in REQUIRED_CHUNK_ID_METADATA
        if field not in metadata
    ]
    if missing_fields:
        raise ChunkIdGenerationError(
            "Cannot generate Chunk ID; missing required Metadata field(s): "
            + ", ".join(missing_fields)
            + "."
        )

    source = _normalize_source(metadata["source"])
    page = _normalize_page(metadata.get("page"))
    chunk_index = _normalize_non_negative_integer(
        "chunk_index",
        metadata["chunk_index"],
    )
    start_index = _normalize_non_negative_integer(
        "start_index",
        metadata["start_index"],
    )

    content_digest = hashlib.sha256(
        document.page_content.encode("utf-8")
    ).hexdigest()
    identity_payload = json.dumps(
        {
            "source": source,
            "page": page,
            "chunk_index": chunk_index,
            "start_index": start_index,
            "content_sha256": content_digest,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    identity_digest = hashlib.sha256(identity_payload.encode("utf-8")).hexdigest()
    return f"chunk-{identity_digest}"


def _normalize_source(value: Any) -> str:
    if isinstance(value, Path):
        value = str(value)
    if not isinstance(value, str) or not value.strip():
        raise ChunkIdGenerationError(
            "Cannot generate Chunk ID; Metadata field 'source' must be a "
            "non-empty string or Path."
        )
    return value.strip()


def _normalize_page(value: Any) -> int | str | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ChunkIdGenerationError(
            "Cannot generate Chunk ID; Metadata field 'page' must be an "
            "integer, string, or None."
        )
    return value


def _normalize_non_negative_integer(field_name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ChunkIdGenerationError(
            f"Cannot generate Chunk ID; Metadata field '{field_name}' must "
            "be a non-negative integer."
        )
    return value
