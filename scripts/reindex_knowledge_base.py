"""Explicitly rebuild local Chroma through a verified staging index and backup."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rag.config.settings import (  # noqa: E402
    get_text_splitter_settings,
    get_vector_store_settings,
)
from rag.embeddings import create_embedding_model  # noqa: E402
from rag.maintenance import (  # noqa: E402
    ReindexSource,
    activate_staging_index,
    discover_reindex_sources,
    require_existing_chroma_directory,
)
from rag.services import IngestionService, IngestionStatus  # noqa: E402
from rag.vectorstores import create_chroma_store  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Build, verify, back up, and activate the replacement index.",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow Hugging Face to download a missing Embedding model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.allow_model_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    try:
        vector_settings = get_vector_store_settings()
        splitter_settings = get_text_splitter_settings()
        embedding_model = create_embedding_model(vector_settings)
        inventory = _read_inventory(
            persist_directory=vector_settings.chroma_persist_directory,
            collection_name=vector_settings.chroma_collection_name,
            embedding_model=embedding_model,
            vector_settings=vector_settings,
        )
        sources: list[ReindexSource] = inventory["sources"]
        print("Reason: the configured Splitter policy changed; persisted Chunk IDs "
              "and boundaries must be rebuilt explicitly.")
        print(f"Mode: {'APPLY' if args.apply else 'DRY RUN'}")
        print(f"Collection: {vector_settings.chroma_collection_name}")
        print(f"Current Documents: {len(sources)}")
        print(f"Current Chunks: {inventory['chunk_count']}")
        print(
            "Sources: "
            + ", ".join(source.path.name for source in sources)
        )
        if not args.apply:
            print("No data changed. Re-run with --apply after closing Streamlit.")
            return 0

        production = vector_settings.chroma_persist_directory.resolve()
        staging = production.parent / f"chroma-rebuild-{uuid4().hex}"
        backup = (
            production.parent
            / "chroma-backups"
            / f"{production.name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        )
        if staging.exists():
            raise FileExistsError("Generated staging index path already exists.")

        staging_summary = _build_staging_index(
            sources=sources,
            staging_directory=staging,
            embedding_model=embedding_model,
            vector_settings=vector_settings,
            splitter_settings=splitter_settings,
        )
        expected_chunk_count = staging_summary["chunk_count"]
        expected_dimension = staging_summary["embedding_dimension"]
        expected_keys = {source.document_key for source in sources}

        def verify_active(path: Path) -> None:
            verified = _read_inventory(
                persist_directory=path,
                collection_name=vector_settings.chroma_collection_name,
                embedding_model=embedding_model,
                vector_settings=vector_settings,
            )
            actual_keys = {
                source.document_key for source in verified["sources"]
            }
            if verified["chunk_count"] != expected_chunk_count:
                raise RuntimeError("Activated index Chunk count mismatch.")
            if verified["embedding_dimension"] != expected_dimension:
                raise RuntimeError("Activated index Embedding dimension mismatch.")
            if actual_keys != expected_keys:
                raise RuntimeError("Activated index document set mismatch.")

        retained_backup = activate_staging_index(
            production_directory=production,
            staging_directory=staging,
            backup_directory=backup,
            verify=verify_active,
        )
        print(f"Reindexed Documents: {len(expected_keys)}")
        print(f"Reindexed Chunks: {expected_chunk_count}")
        print(f"Embedding Dimension: {expected_dimension}")
        print(
            "Backup retained: "
            f"data/chroma-backups/{retained_backup.name}"
        )
        print("Reindex completed.")
        return 0
    except Exception as exc:
        print(
            "[FAIL] Reindex did not complete. Existing or restored production "
            f"data was preserved when possible ({type(exc).__name__})."
        )
        return 1


def _read_inventory(
    *,
    persist_directory: Path,
    collection_name: str,
    embedding_model: Any,
    vector_settings: Any,
) -> dict[str, Any]:
    persist_directory = require_existing_chroma_directory(persist_directory)
    store = create_chroma_store(
        embedding_model,
        vector_settings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    try:
        records = store.vectorstore._collection.get(include=["metadatas"])
        metadatas = records.get("metadatas", []) or []
        sources = discover_reindex_sources(metadatas)
        return {
            "sources": sources,
            "chunk_count": store.count(),
            "embedding_dimension": store.embedding_dimension,
        }
    finally:
        store.close()


def _build_staging_index(
    *,
    sources: list[ReindexSource],
    staging_directory: Path,
    embedding_model: Any,
    vector_settings: Any,
    splitter_settings: Any,
) -> dict[str, int]:
    if not sources:
        raise ValueError("The current Collection has no documents to rebuild.")
    store = create_chroma_store(
        embedding_model,
        vector_settings,
        persist_directory=staging_directory,
        collection_name=vector_settings.chroma_collection_name,
    )
    try:
        service = IngestionService(
            embedding_model=embedding_model,
            vector_store=store,
            settings=splitter_settings,
        )
        for source in sources:
            result = service.ingest_file(
                source.path,
                document_key=source.document_key,
                replace_existing=True,
            )
            if result.status not in {
                IngestionStatus.SUCCESS.value,
                IngestionStatus.PARTIAL_SUCCESS.value,
            }:
                raise RuntimeError(
                    "A source document did not produce a valid staging index."
                )

        records = store.vectorstore._collection.get(include=["metadatas"])
        metadatas = records.get("metadatas", []) or []
        staged_sources = discover_reindex_sources(metadatas)
        if {source.document_key for source in staged_sources} != {
            source.document_key for source in sources
        }:
            raise RuntimeError("Staging index document set mismatch.")
        chunk_count = store.count()
        if chunk_count <= 0:
            raise RuntimeError("Staging index contains no Chunks.")
        return {
            "chunk_count": chunk_count,
            "embedding_dimension": store.embedding_dimension,
        }
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
