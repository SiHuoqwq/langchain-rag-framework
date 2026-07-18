"""Service integration tests with temporary files, Chroma, and fake models."""

import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag.config.settings import TextSplitterSettings, VectorStoreSettings
from rag.llms.deepseek import create_deepseek_llm
from rag.retrievers import create_retriever
from rag.services import (
    IngestionService,
    IngestionStatus,
    QueryService,
    create_query_service,
)
from rag.vectorstores import create_chroma_store


RUN_SERVICE_INTEGRATION_TESTS = os.getenv("RUN_SERVICE_INTEGRATION_TESTS") == "1"


def temporary_directory():
    preferred_parent = Path("D:/Codex/Temp")
    if preferred_parent.is_dir():
        return tempfile.TemporaryDirectory(dir=preferred_parent)
    return tempfile.TemporaryDirectory()


class CharacterTokenizer:
    def __call__(self, text: str, **kwargs) -> dict[str, list[int]]:
        del kwargs
        return {"input_ids": list(range(len(text) + 2))}


class FakeSentenceTransformerClient:
    tokenizer = CharacterTokenizer()
    max_seq_length = 4096


class ServiceEmbeddings(Embeddings):
    model_name = "service-deterministic-embedding"
    client = FakeSentenceTransformerClient()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    @staticmethod
    def _embed(text: str) -> list[float]:
        normalized = text.lower()
        if "python" in normalized:
            vector = [1.0, 0.0, 0.0]
        elif "java" in normalized:
            vector = [0.0, 1.0, 0.0]
        else:
            vector = [0.0, 0.0, 1.0]
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector]


class FakeChatModel:
    def __init__(self) -> None:
        self.calls: list[object] = []
        self.runnable = RunnableLambda(self._invoke)

    def _invoke(self, prompt_value: object) -> AIMessage:
        self.calls.append(prompt_value)
        return AIMessage(content="依据 [S1]，这是知识库中的回答。")


class ServiceIntegrationTests(unittest.TestCase):
    def _vector_settings(self) -> VectorStoreSettings:
        with patch.dict(
            os.environ,
            {
                "EMBEDDING_PROVIDER": "fake",
                "EMBEDDING_MODEL_NAME": ServiceEmbeddings.model_name,
            },
            clear=False,
        ):
            return VectorStoreSettings(_env_file=None)

    def _ingestion_service(self, directory: str, collection_name: str):
        embedding = ServiceEmbeddings()
        store = create_chroma_store(
            embedding,
            self._vector_settings(),
            persist_directory=directory,
            collection_name=collection_name,
        )
        service = IngestionService(
            embedding_model=embedding,
            vector_store=store,
            settings=TextSplitterSettings(
                text_splitter_chunk_size=80,
                text_splitter_chunk_overlap=10,
                _env_file=None,
            ),
        )
        return embedding, store, service

    def test_ingest_update_duplicate_reject_and_query_after_reload(self) -> None:
        with temporary_directory() as directory, tempfile.TemporaryDirectory() as files:
            file_path = Path(files) / "knowledge.txt"
            file_path.write_text(
                "Python 是一种编程语言，可以用于软件开发和数据分析。" * 8,
                encoding="utf-8",
            )
            key = "manuals/knowledge.txt"
            embedding, store, service = self._ingestion_service(
                directory,
                "rag-step9-services",
            )
            try:
                first = service.ingest_file(file_path, document_key=key)
                first_count = store.count()
                self.assertEqual(first.status, IngestionStatus.SUCCESS.value)
                self.assertGreater(first.chunk_count, 0)
                self.assertEqual(first_count, first.written_count)
                self.assertTrue(
                    all(
                        chunk_id in first.ids
                        for chunk_id in store.get_ids_by_filter(
                            {"document_key": key}
                        )
                    )
                )

                duplicate = service.ingest_file(file_path, document_key=key)
                self.assertEqual(store.count(), first_count)
                self.assertEqual(duplicate.stale_deleted_count, 0)

                file_path.write_text(
                    "Java 是一种面向对象的编程语言，常用于企业应用。" * 8,
                    encoding="utf-8",
                )
                updated = service.ingest_file(file_path, document_key=key)
                self.assertEqual(updated.status, IngestionStatus.SUCCESS.value)
                self.assertGreater(updated.stale_deleted_count, 0)
                self.assertEqual(store.count(), updated.written_count)
                self.assertEqual(
                    len(store.get_ids_by_filter({"document_key": key})),
                    updated.written_count,
                )

                file_path.write_text("   \n\t  ", encoding="utf-8")
                rejected = service.ingest_file(file_path, document_key=key)
                self.assertEqual(rejected.status, IngestionStatus.REJECTED.value)
                self.assertEqual(store.count(), updated.written_count)
            finally:
                store.close()

            reopened_embedding, reopened_store, reopened_service = self._ingestion_service(
                directory,
                "rag-step9-services",
            )
            try:
                self.assertEqual(reopened_store.count(), updated.written_count)
                chat_model = FakeChatModel()
                query_service = QueryService(
                    retriever=create_retriever(reopened_store, top_k=2),
                    llm=chat_model.runnable,
                )
                result = query_service.ask("Java 能做什么？")
                self.assertTrue(result.answer)
                self.assertFalse(result.refused_due_to_no_context)
                self.assertTrue(result.sources)
                self.assertEqual(result.sources[0].source, str(file_path.resolve()))
                self.assertEqual(result.sources[0].document_key, key)
                self.assertIsNotNone(result.sources[0].chunk_index)
                self.assertEqual(
                    result.used_documents[0].metadata["document_key"],
                    key,
                )
                self.assertEqual(
                    result.used_documents[0].metadata["source"],
                    str(file_path.resolve()),
                )
                self.assertEqual(len(chat_model.calls), 1)
            finally:
                reopened_store.close()

    def test_continue_on_error_returns_independent_failed_results(self) -> None:
        with temporary_directory() as directory, tempfile.TemporaryDirectory() as files:
            valid_path = Path(files) / "valid.txt"
            valid_path.write_text("Python 知识库内容。" * 8, encoding="utf-8")
            missing_path = Path(files) / "missing.txt"
            _, store, service = self._ingestion_service(directory, "rag-step9-batch")
            try:
                results = service.ingest_files(
                    [valid_path, missing_path],
                    continue_on_error=True,
                )
                self.assertEqual(len(results), 2)
                self.assertEqual(results[0].status, IngestionStatus.SUCCESS.value)
                self.assertEqual(results[1].status, IngestionStatus.FAILED.value)
                self.assertIn("FileNotFoundError", results[1].error or "")
            finally:
                store.close()


@unittest.skipUnless(
    RUN_SERVICE_INTEGRATION_TESTS,
    "Set RUN_SERVICE_INTEGRATION_TESTS=1 to call the real DeepSeek API.",
)
class RealDeepSeekServiceSmokeTests(unittest.TestCase):
    def test_query_service_real_deepseek_smoke(self) -> None:
        document = Document(
            page_content="RAG 先检索知识库，再依据上下文生成回答。",
            metadata={"source": "service-smoke.txt", "page": 0},
        )
        query_service = create_query_service(
            retriever=RunnableLambda(lambda question: [document]),
            llm=create_deepseek_llm(),
        )

        result = query_service.ask("根据资料，RAG 的流程是什么？")

        self.assertTrue(result.answer.strip())
        self.assertTrue(result.sources)
        self.assertEqual(result.sources[0].source, "service-smoke.txt")


if __name__ == "__main__":
    unittest.main()
