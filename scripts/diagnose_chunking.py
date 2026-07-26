"""Diagnose one supported file's Chunk boundaries without printing its body."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rag.config.settings import (  # noqa: E402
    get_embedding_settings,
    get_text_splitter_settings,
)
from rag.document_loaders import load_documents  # noqa: E402
from rag.embeddings import create_embedding_model  # noqa: E402
from rag.preprocessing import preprocess_documents  # noqa: E402
from rag.text_splitters import split_documents  # noqa: E402
from rag.text_splitters.diagnostics import (  # noqa: E402
    analyze_chunks,
    report_to_dict,
)
from rag.text_splitters.factory import DEFAULT_SEPARATORS  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="PDF, TXT, MD, or Markdown file.")
    parser.add_argument(
        "--compare-legacy",
        action="store_true",
        help="Also report the former LangChain default-separator behavior.",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow Hugging Face to download a missing Embedding model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        file_path = args.file.expanduser().resolve()
        if not args.allow_model_download:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        loaded = load_documents(file_path)
        preprocessing = preprocess_documents(loaded)
        if not preprocessing.accepted_documents:
            raise ValueError("All loaded Documents were rejected during preprocessing.")

        splitter_settings = get_text_splitter_settings()
        embedding_settings = get_embedding_settings()
        embedding_model = create_embedding_model(embedding_settings)
        current_chunks = split_documents(
            preprocessing.accepted_documents,
            settings=splitter_settings,
        )
        payload: dict[str, object] = {
            "file": file_path.name,
            "embedding_model": embedding_settings.embedding_model_name,
            "chunk_size_characters": splitter_settings.text_splitter_chunk_size,
            "chunk_overlap_characters": (
                splitter_settings.text_splitter_chunk_overlap
            ),
            "separators": list(DEFAULT_SEPARATORS),
            "keep_separator": "end",
            "current": report_to_dict(
                analyze_chunks(
                    current_chunks,
                    embedding_model,
                    source_documents=preprocessing.accepted_documents,
                )
            ),
        }
        if args.compare_legacy:
            legacy_chunks = _split_with_legacy_defaults(
                preprocessing.accepted_documents,
                chunk_size=splitter_settings.text_splitter_chunk_size,
                chunk_overlap=splitter_settings.text_splitter_chunk_overlap,
            )
            payload["legacy_default_separators"] = report_to_dict(
                analyze_chunks(
                    legacy_chunks,
                    embedding_model,
                    source_documents=preprocessing.accepted_documents,
                )
            )

        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"[FAIL] Chunk diagnostics: {type(exc).__name__}: {exc}")
        return 1


def _split_with_legacy_defaults(
    documents: list[Document],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    chunks: list[Document] = []
    for document in documents:
        source_chunks = splitter.create_documents(
            [document.page_content],
            metadatas=[deepcopy(document.metadata)],
        )
        for chunk_index, chunk in enumerate(source_chunks):
            metadata = deepcopy(chunk.metadata)
            metadata["chunk_index"] = chunk_index
            chunks.append(
                Document(page_content=chunk.page_content, metadata=metadata)
            )
    return chunks


if __name__ == "__main__":
    raise SystemExit(main())
