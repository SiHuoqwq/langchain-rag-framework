"""Chroma persistence and real Embedding integration tests."""

import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.config.settings import VectorStoreSettings
from rag.embeddings import create_embedding_model
from rag.preprocessing import preprocess_documents
from rag.text_splitters import split_documents
from rag.vectorstores import (
    EmbeddingModelMismatchError,
    create_chroma_store,
)


RUN_VECTORSTORE_INTEGRATION_TESTS = (
    os.getenv("RUN_VECTORSTORE_INTEGRATION_TESTS") == "1"
)


def temporary_directory():
    preferred_parent = Path("D:/Codex/Temp")
    if preferred_parent.is_dir():
        return tempfile.TemporaryDirectory(dir=preferred_parent)
    return tempfile.TemporaryDirectory()


def shutdown_raw_chroma(vectorstore: Chroma) -> None:
    client = vectorstore._client
    system = getattr(client, "_system", None)
    if system is not None and callable(getattr(system, "stop", None)):
        system.stop()
    clear_cache = getattr(client, "clear_system_cache", None)
    if callable(clear_cache):
        clear_cache()


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0]


class ChromaUpsertBehaviorTests(unittest.TestCase):
    """Codify the actual langchain-chroma 0.2.0 duplicate-ID behavior."""

    def test_add_documents_with_duplicate_id_updates_without_counting_twice(self) -> None:
        with temporary_directory() as temporary_directory_path:
            store = Chroma(
                collection_name="upsert-behavior",
                embedding_function=FakeEmbeddings(),
                persist_directory=temporary_directory_path,
                collection_metadata={"hnsw:space": "cosine"},
            )
            try:
                store.add_documents(
                    [Document(page_content="first")],
                    ids=["stable-id"],
                )
                store.add_documents(
                    [Document(page_content="updated")],
                    ids=["stable-id"],
                )

                self.assertEqual(store._collection.count(), 1)
                saved = store._collection.get(ids=["stable-id"])
                self.assertEqual(saved["documents"], ["updated"])
            finally:
                shutdown_raw_chroma(store)


@unittest.skipUnless(
    RUN_VECTORSTORE_INTEGRATION_TESTS,
    "Set RUN_VECTORSTORE_INTEGRATION_TESTS=1; this test loads the real Embedding model.",
)
class RealChromaStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.embedding_model = create_embedding_model()
        model_name = getattr(
            cls.embedding_model,
            "model_name",
            "BAAI/bge-small-zh-v1.5",
        )
        with patch.dict(
            os.environ,
            {
                "EMBEDDING_PROVIDER": "huggingface",
                "EMBEDDING_MODEL_NAME": str(model_name),
            },
            clear=False,
        ):
            cls.embedding_settings = VectorStoreSettings(_env_file=None)

    def _create_store(self, persist_directory: str, collection_name: str):
        return create_chroma_store(
            self.embedding_model,
            self.embedding_settings,
            persist_directory=persist_directory,
            collection_name=collection_name,
        )

    def test_persistence_idempotency_metadata_search_and_delete(self) -> None:
        documents = [
            Document(
                page_content=(
                    "Python 是一种编程语言，可以用于软件开发和人工智能应用。"
                )
                * 8,
                metadata={
                    "source": "python.txt",
                    "file_type": "txt",
                    "page": 0,
                },
            ),
            Document(
                page_content=(
                    "Python is useful for software development and data processing. "
                )
                * 8,
                metadata={
                    "source": "python-en.txt",
                    "file_type": "txt",
                    "page": 0,
                },
            ),
            Document(
                page_content=(
                    "今天的天气适合去公园散步，香蕉和苹果是常见水果。"
                )
                * 8,
                metadata={
                    "source": "unrelated.txt",
                    "file_type": "txt",
                    "page": 0,
                },
            ),
        ]
        preprocessing_result = preprocess_documents(documents)
        chunks = split_documents(preprocessing_result.accepted_documents)

        with temporary_directory() as temporary_directory_path:
            collection_name = "rag-step6-persistence"
            store = self._create_store(temporary_directory_path, collection_name)
            try:
                first_write = store.add_validated_documents(chunks)
                count_after_first = store.count()
                second_write = store.add_validated_documents(chunks)

                self.assertEqual(first_write.attempted_count, len(chunks))
                self.assertEqual(first_write.written_count, len(first_write.ids))
                self.assertEqual(second_write.ids, first_write.ids)
                self.assertEqual(store.count(), count_after_first)
                self.assertEqual(count_after_first, len(first_write.ids))
                self.assertEqual(store.collection_metadata["distance_function"], "cosine")
                self.assertEqual(
                    store.collection_metadata["embedding_dimension"],
                    512,
                )
            finally:
                store.close()

            reopened = self._create_store(temporary_directory_path, collection_name)
            try:
                self.assertEqual(reopened.count(), count_after_first)
                saved = reopened.vectorstore.get(
                    ids=first_write.ids,
                    include=["metadatas", "documents", "embeddings"],
                )
                self.assertEqual(len(saved["metadatas"]), count_after_first)
                self.assertEqual(len(saved["embeddings"]), count_after_first)
                for metadata, embedding in zip(
                    saved["metadatas"],
                    saved["embeddings"],
                ):
                    for field in (
                        "source",
                        "file_type",
                        "page",
                        "chunk_index",
                        "start_index",
                        "original_length",
                        "cleaned_length",
                        "preprocessed",
                    ):
                        self.assertIn(field, metadata)
                    self.assertTrue(
                        all(math.isfinite(value) for value in embedding)
                    )

                matches = reopened.similarity_search(
                    "Python 能用于软件开发吗？",
                    k=3,
                )
                self.assertTrue(matches)
                self.assertIn("Python", matches[0].page_content)

                delete_id = first_write.ids[-1]
                reopened.delete([delete_id])
                self.assertEqual(reopened.count(), count_after_first - 1)
            finally:
                reopened.close()

    def test_incompatible_embedding_dimension_is_rejected(self) -> None:
        class ThreeDimensionEmbedding(Embeddings):
            model_name = "BAAI/bge-small-zh-v1.5"

            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return [[0.0, 0.0, 0.0] for _ in texts]

            def embed_query(self, text: str) -> list[float]:
                del text
                return [0.0, 0.0, 0.0]

        document = Document(
            page_content="Python 是一种编程语言。" * 5,
            metadata={
                "source": "dimension.txt",
                "file_type": "txt",
                "page": 0,
                "chunk_index": 0,
                "start_index": 0,
            },
        )

        with temporary_directory() as temporary_directory_path:
            collection_name = "rag-step6-dimension"
            original = self._create_store(
                temporary_directory_path,
                collection_name,
            )
            original.add_documents([document])
            original.close()

            with self.assertRaises(EmbeddingModelMismatchError):
                create_chroma_store(
                    ThreeDimensionEmbedding(),
                    self.embedding_settings,
                    persist_directory=temporary_directory_path,
                    collection_name=collection_name,
                )


if __name__ == "__main__":
    unittest.main()
