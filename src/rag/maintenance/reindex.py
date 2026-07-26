"""Safe primitives for staging and activating a rebuilt local Chroma index."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ReindexSourceConflictError(ValueError):
    """Raised when persisted metadata cannot identify one source per document."""


@dataclass(frozen=True, slots=True)
class ReindexSource:
    """One logical knowledge document selected for explicit reindexing."""

    document_key: str
    path: Path


def require_existing_chroma_directory(value: str | Path) -> Path:
    """Validate a production Chroma path without creating files or directories."""

    path = Path(value).expanduser().resolve()
    database_file = path / "chroma.sqlite3"
    if not path.is_dir() or not database_file.is_file():
        raise FileNotFoundError("Configured production Chroma index does not exist.")
    return path


def discover_reindex_sources(
    metadatas: list[dict[str, Any] | None],
) -> list[ReindexSource]:
    """Resolve one existing local source file for each persisted document key."""

    if not isinstance(metadatas, list):
        raise TypeError("metadatas must be a list.")

    source_by_key: dict[str, Path] = {}
    for index, metadata in enumerate(metadatas):
        if not isinstance(metadata, dict):
            raise ValueError(f"metadatas[{index}] must be a metadata dictionary.")
        raw_key = metadata.get("document_key")
        raw_source = metadata.get("source")
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError(
                f"metadatas[{index}] is missing a non-empty document_key."
            )
        if not isinstance(raw_source, (str, Path)) or not str(raw_source).strip():
            raise ValueError(f"metadatas[{index}] is missing a source path.")

        document_key = raw_key.strip()
        source_path = Path(raw_source).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Reindex source does not exist for document_key={document_key!r}."
            )

        existing = source_by_key.get(document_key)
        if existing is not None and existing != source_path:
            raise ReindexSourceConflictError(
                "One document_key points to multiple persisted source files: "
                f"{document_key!r}."
            )
        source_by_key[document_key] = source_path

    return [
        ReindexSource(document_key=key, path=source_by_key[key])
        for key in sorted(source_by_key)
    ]


def activate_staging_index(
    *,
    production_directory: str | Path,
    staging_directory: str | Path,
    backup_directory: str | Path,
    verify: Callable[[Path], None],
) -> Path:
    """Activate a complete staging index while retaining or restoring the old one."""

    if not callable(verify):
        raise TypeError("verify must be callable.")
    production = Path(production_directory).expanduser().resolve()
    staging = Path(staging_directory).expanduser().resolve()
    backup = Path(backup_directory).expanduser().resolve()
    if len({production, staging, backup}) != 3:
        raise ValueError("production, staging, and backup paths must be distinct.")
    if not production.is_dir():
        raise FileNotFoundError(f"Production index directory is missing: {production}")
    if not staging.is_dir():
        raise FileNotFoundError(f"Staging index directory is missing: {staging}")
    if backup.exists():
        raise FileExistsError(f"Backup index path already exists: {backup}")
    failed_new = backup.with_name(f"{backup.name}-failed-new")
    if failed_new.exists():
        raise FileExistsError(
            f"Failed-new preservation path already exists: {failed_new}"
        )

    backup.parent.mkdir(parents=True, exist_ok=True)
    production.rename(backup)
    try:
        staging.rename(production)
    except Exception:
        backup.rename(production)
        raise

    try:
        verify(production)
    except Exception:
        production.rename(failed_new)
        backup.rename(production)
        raise

    return backup


__all__ = [
    "ReindexSource",
    "ReindexSourceConflictError",
    "activate_staging_index",
    "discover_reindex_sources",
    "require_existing_chroma_directory",
]
