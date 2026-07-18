"""Deterministic command-line smoke test for the full local RAG workflow."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from langchain_core.embeddings import Embeddings  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

from rag.chains import RagResult  # noqa: E402
from rag.config.settings import (  # noqa: E402
    RagSettings,
    RetrieverSettings,
    TextSplitterSettings,
    VectorStoreSettings,
    get_settings,
)
from rag.llms.deepseek import create_deepseek_llm  # noqa: E402
from rag.retrievers import create_retriever  # noqa: E402
from rag.services import IngestionService, QueryService  # noqa: E402
from rag.vectorstores import create_chroma_store  # noqa: E402


class SmokeTokenizer:
    def __call__(self, text: str, **kwargs) -> dict[str, list[int]]:
        del kwargs
        return {"input_ids": list(range(len(text) + 2))}


class SmokeEmbeddingClient:
    tokenizer = SmokeTokenizer()
    max_seq_length = 4096


class SmokeEmbeddings(Embeddings):
    model_name = "smoke-deterministic-embedding"
    client = SmokeEmbeddingClient()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    @staticmethod
    def _embed(text: str) -> list[float]:
        normalized = text.casefold()
        if "java" in normalized:
            vector = [0.0, 1.0, 0.0]
        elif "python" in normalized or "编程语言" in normalized:
            vector = [1.0, 0.0, 0.0]
        else:
            vector = [0.0, 0.0, 1.0]
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real-llm",
        action="store_true",
        help="Use one real DeepSeek call instead of the deterministic chat model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    embedding = SmokeEmbeddings()
    preferred_parent = Path("D:/Codex/Temp")
    temporary_parent = preferred_parent if preferred_parent.is_dir() else None

    try:
        with tempfile.TemporaryDirectory(dir=temporary_parent) as directory, tempfile.TemporaryDirectory(dir=temporary_parent) as files:
            file_path = Path(files) / "manual.txt"
            file_path.write_text(
                "Python 是一种编程语言，可用于软件开发。",
                encoding="utf-8",
            )
            vector_settings = VectorStoreSettings(
                EMBEDDING_PROVIDER="fake",
                EMBEDDING_MODEL_NAME=embedding.model_name,
                CHROMA_PERSIST_DIRECTORY=directory,
                CHROMA_COLLECTION_NAME="smoke-test",
                _env_file=None,
            )
            splitter_settings = TextSplitterSettings(
                TEXT_SPLITTER_CHUNK_SIZE=450,
                TEXT_SPLITTER_CHUNK_OVERLAP=80,
                _env_file=None,
            )
            retriever_settings = RetrieverSettings(
                RETRIEVER_SEARCH_TYPE="similarity",
                RETRIEVER_TOP_K=2,
                RETRIEVER_MAX_DISTANCE=0.35,
                _env_file=None,
            )
            store = create_chroma_store(embedding, vector_settings)
            ingestion = IngestionService(
                embedding_model=embedding,
                vector_store=store,
                settings=splitter_settings,
            )
            first = ingestion.ingest_file(
                file_path,
                document_key="uploads/manual.txt",
            )
            _require(first.written_count == 1, "initial document was not written")

            retriever = create_retriever(store, retriever_settings)
            llm = _create_chat_model(args.real_llm)
            query_service = QueryService(
                retriever=retriever,
                llm=llm,
                settings=RagSettings(_env_file=None),
            )
            answer = query_service.ask("Python 是什么？")
            _require(bool(answer.answer.strip()), "knowledge question returned no answer")
            _require(bool(answer.sources), "answer did not contain a source")
            _require(
                answer.sources[0].document_key == "uploads/manual.txt",
                "source document_key was not preserved",
            )
            refused = query_service.ask("量子烹饪的内部配方是什么？")
            _require(refused.refused_due_to_no_context, "unknown question was not refused")

            file_path.write_text(
                "Java 是一种面向对象的编程语言，常用于企业应用。",
                encoding="utf-8",
            )
            updated = ingestion.ingest_file(
                file_path,
                document_key="uploads/manual.txt",
            )
            _require(updated.stale_deleted_count > 0, "old Chunks were not replaced")
            store.close()

            reopened = create_chroma_store(embedding, vector_settings)
            try:
                _require(reopened.count() == updated.written_count, "reloaded count mismatch")
                reopened_retriever = create_retriever(reopened, retriever_settings)
                reopened_query = QueryService(
                    retriever=reopened_retriever,
                    llm=_create_chat_model(False),
                    settings=RagSettings(_env_file=None),
                )
                reloaded_result = reopened_query.ask("Java 能做什么？")
                _require(bool(reloaded_result.sources), "reloaded store was not searchable")
            finally:
                reopened.close()

        print("[PASS] smoke workflow: load -> preprocess -> split -> validate -> Chroma -> query")
        print("[PASS] duplicate replacement, refusal, reload persistence, and cleanup")
        if args.real_llm:
            print("[INFO] one real DeepSeek call was executed")
        else:
            print("[INFO] deterministic Fake Chat Model used; no API key was read")
        return 0
    except Exception as exc:
        print(f"[FAIL] smoke workflow: {type(exc).__name__}")
        return 1


def _create_chat_model(real_llm: bool):
    if real_llm:
        return create_deepseek_llm(get_settings())
    return RunnableLambda(
        lambda prompt: AIMessage(content="根据知识库资料回答 [S1]")
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


if __name__ == "__main__":
    raise SystemExit(main())
