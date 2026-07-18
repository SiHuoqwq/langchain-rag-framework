"""Inspect Chroma metadata and counts without printing document contents by default."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rag.config.settings import get_vector_store_settings  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview",
        type=int,
        default=0,
        help="Show at most N bounded previews (default: disabled).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.preview < 0 or args.preview > 3:
        print("[FAIL] --preview must be between 0 and 3.")
        return 1
    try:
        settings = get_vector_store_settings()
        import chromadb

        database_file = settings.chroma_persist_directory / "chroma.sqlite3"
        if not database_file.is_file():
            raise FileNotFoundError("Configured Chroma database does not exist.")
        client = chromadb.PersistentClient(path=str(settings.chroma_persist_directory))
        collection = client.get_collection(settings.chroma_collection_name)
        records = collection.get(
            include=["metadatas"] if args.preview == 0 else ["metadatas", "documents"],
        )
        metadatas = records.get("metadatas", []) or []
        print(f"Collection Name: {settings.chroma_collection_name}")
        print(f"Chunk Count: {collection.count()}")

        grouped: dict[str, dict[str, object]] = defaultdict(
            lambda: {"count": 0, "file_types": Counter(), "pages": []}
        )
        file_types: Counter[str] = Counter()
        pages: list[int] = []
        for metadata in metadatas:
            if not isinstance(metadata, dict):
                continue
            key = _safe_document_key(metadata.get("document_key"))
            file_type = str(metadata.get("file_type") or "unknown")
            group = grouped[key]
            group["count"] = int(group["count"]) + 1
            group["file_types"][file_type] += 1
            file_types[file_type] += 1
            page = metadata.get("page")
            if isinstance(page, int) and not isinstance(page, bool):
                pages.append(page)
                group["pages"].append(page)

        print(f"Document Key Count: {len(grouped)}")
        print(f"File Type Distribution: {dict(sorted(file_types.items()))}")
        if pages:
            print(f"Page Range: {min(pages)} - {max(pages)}")
        else:
            print("Page Range: unavailable")
        print("Document Keys:")
        for key, group in sorted(grouped.items()):
            key_pages = group["pages"]
            page_text = (
                f"{min(key_pages)}-{max(key_pages)}"
                if key_pages
                else "unavailable"
            )
            print(
                f"  - {key}: chunks={group['count']}, "
                f"file_types={dict(sorted(group['file_types'].items()))}, "
                f"pages={page_text}"
            )

        metadata = collection.metadata or {}
        print("Collection Embedding Configuration:")
        for field in (
            "embedding_provider",
            "embedding_model_name",
            "embedding_dimension",
            "distance_function",
        ):
            print(f"  - {field}: {metadata.get(field, '<missing>')}")

        if args.preview:
            documents = records.get("documents", []) or []
            print("Bounded previews:")
            for index, document in enumerate(documents[: args.preview], start=1):
                print(f"  - preview_{index}: {_safe_preview(document)}")
        return 0
    except Exception as exc:
        print(f"[FAIL] knowledge base inspection: {type(exc).__name__}")
        return 1


def _safe_document_key(value: object) -> str:
    candidate = str(value or "<missing>")
    normalized = candidate.replace("\\", "/")
    if re.match(r"^[A-Za-z]:/", normalized) or normalized.startswith("/"):
        return Path(normalized).name or "<absolute-key>"
    return normalized[:160]


def _safe_preview(value: object) -> str:
    text = str(value or "").replace("\r", " ").replace("\n", " ").strip()
    text = re.sub(r"[A-Za-z]:[/\\][^\s]+", "[PATH]", text)
    text = re.sub(r"\\\\[^\s]+", "[PATH]", text)
    return text[:120] + ("…" if len(text) > 120 else "")


if __name__ == "__main__":
    raise SystemExit(main())
