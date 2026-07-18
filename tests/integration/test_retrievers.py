"""Retriever integration tests using temporary persistent Chroma stores."""

import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.config.settings import VectorStoreSettings
from rag.embeddings import create_embedding_model
from rag.retrievers import create_retriever, search_with_scores
from rag.vectorstores import create_chroma_store


RUN_RETRIEVER_INTEGRATION_TESTS = (
    os.getenv("RUN_RETRIEVER_INTEGRATION_TESTS") == "1"
)


def temporary_directory():
    preferred_parent = Path("D:/Codex/Temp")
    if preferred_parent.is_dir():
        return tempfile.TemporaryDirectory(dir=preferred_parent)
    return tempfile.TemporaryDirectory()


class CharacterTokenizer:
    """Small tokenizer stub used only by the pre-Embedding length validator."""

    def __call__(self, text: str, **kwargs) -> dict[str, list[int]]:
        del kwargs
        return {"input_ids": list(range(len(text) + 2))}


class FakeSentenceTransformerClient:
    tokenizer = CharacterTokenizer()
    max_seq_length = 4096


class DeterministicTopicEmbeddings(Embeddings):
    """Network-free vectors with stable topic relationships."""

    model_name = "deterministic-topic-embedding"
    client = FakeSentenceTransformerClient()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    @staticmethod
    def _embed(text: str) -> list[float]:
        normalized = text.lower()
        if "python duplicate" in normalized:
            vector = [0.998, 0.063, 0.0, 0.0]
        elif "python" in normalized:
            vector = [1.0, 0.0, 0.0, 0.0]
        elif "java" in normalized:
            vector = [0.8, 0.6, 0.0, 0.0]
        elif "rag" in normalized or "检索" in normalized:
            vector = [0.55, 0.2, 0.81, 0.0]
        elif "水果" in normalized or "fruit" in normalized:
            vector = [0.0, 0.0, 0.0, 1.0]
        else:
            vector = [0.0, 1.0, 0.0, 0.0]
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector]


def make_documents() -> list[Document]:
    records = (
        ("Python 可以用于自动化、Web 开发和数据分析。", "python.txt", "txt", 0),
        ("Python duplicate: Python 常用于软件开发和自动化。", "python-duplicate.md", "md", 0),
        ("Java 是一种面向对象的编程语言，常用于企业应用。", "java.txt", "txt", 1),
        ("水果种植需要根据土壤和气候安排灌溉。", "fruit.txt", "txt", 2),
        ("RAG 检索系统先查找相关知识，再把上下文交给模型。", "rag.md", "md", 3),
        ("海洋潮汐主要受到月球引力影响。", "unrelated.txt", "txt", 4),
    )
    return [
        Document(
            page_content=content,
            metadata={
                "source": source,
                "file_type": file_type,
                "page": page,
                "chunk_index": 0,
                "start_index": 0,
            },
        )
        for content, source, file_type, page in records
    ]


class DeterministicRetrieverIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.embedding_model = DeterministicTopicEmbeddings()
        with patch.dict(
            os.environ,
            {
                "EMBEDDING_PROVIDER": "fake",
                "EMBEDDING_MODEL_NAME": self.embedding_model.model_name,
            },
            clear=False,
        ):
            self.settings = VectorStoreSettings(_env_file=None)

    def _create_store(self, directory: str, collection_name: str):
        return create_chroma_store(
            self.embedding_model,
            self.settings,
            persist_directory=directory,
            collection_name=collection_name,
        )

    def test_similarity_scores_filters_threshold_mmr_and_persistence(self) -> None:
        documents = make_documents()
        with temporary_directory() as directory:
            collection_name = "rag-step7-deterministic"
            store = self._create_store(directory, collection_name)
            try:
                store.add_validated_documents(documents)

                scored = search_with_scores(store, "Python 能做什么", top_k=3)
                self.assertEqual(scored.returned_count, 3)
                self.assertEqual(scored.items[0].source, "python.txt")
                self.assertEqual(scored.items[0].rank, 1)
                self.assertEqual(scored.score_type, "cosine_distance")
                self.assertAlmostEqual(scored.items[0].score, 0.0, places=6)
                for field in ("source", "file_type", "page", "chunk_index", "start_index"):
                    self.assertIn(field, scored.items[0].document.metadata)
                saved = store.vectorstore.get(include=["embeddings"])
                self.assertTrue(
                    all(
                        math.isfinite(value)
                        for embedding in saved["embeddings"]
                        for value in embedding
                    )
                )
                self.assertLessEqual(
                    scored.items[0].score,
                    scored.items[1].score,
                )

                source_filter = {"source": "java.txt"}
                source_snapshot = dict(source_filter)
                by_source = search_with_scores(
                    store,
                    "Python 能做什么",
                    top_k=4,
                    metadata_filter=source_filter,
                )
                self.assertEqual(source_filter, source_snapshot)
                self.assertEqual(
                    [item.source for item in by_source.items],
                    ["java.txt"],
                )
                by_file_type = search_with_scores(
                    store,
                    "Python 能做什么",
                    top_k=6,
                    metadata_filter={"file_type": "md"},
                )
                self.assertTrue(by_file_type.items)
                self.assertTrue(
                    all(
                        item.document.metadata["file_type"] == "md"
                        for item in by_file_type.items
                    )
                )
                by_page = search_with_scores(
                    store,
                    "Python 能做什么",
                    top_k=4,
                    metadata_filter={"page": 2},
                )
                self.assertEqual([item.source for item in by_page.items], ["fruit.txt"])

                thresholded = search_with_scores(
                    store,
                    "Python 能做什么",
                    top_k=6,
                    max_distance=0.01,
                )
                self.assertGreaterEqual(thresholded.returned_count, 1)
                self.assertLess(thresholded.returned_count, 6)
                no_result = search_with_scores(
                    store,
                    "Python 能做什么",
                    top_k=6,
                    max_distance=0.0,
                    metadata_filter={"source": "fruit.txt"},
                )
                self.assertEqual(no_result.items, [])

                similarity = create_retriever(
                    store,
                    search_type="similarity",
                    top_k=3,
                ).invoke("Python 能做什么")
                mmr = create_retriever(
                    store,
                    search_type="mmr",
                    top_k=3,
                    fetch_k=6,
                    lambda_mult=0.0,
                ).invoke("Python 能做什么")
                self.assertEqual(len(similarity), 3)
                self.assertEqual(len(mmr), 3)
                similarity_python_count = sum(
                    "python" in document.page_content.lower()
                    for document in similarity
                )
                mmr_python_count = sum(
                    "python" in document.page_content.lower()
                    for document in mmr
                )
                self.assertLess(mmr_python_count, similarity_python_count)
            finally:
                store.close()

            reopened = self._create_store(directory, collection_name)
            try:
                matches = create_retriever(
                    reopened,
                    search_type="similarity",
                    top_k=2,
                ).invoke("Python 能做什么")
                self.assertEqual(len(matches), 2)
                self.assertIn("Python", matches[0].page_content)
            finally:
                reopened.close()


@unittest.skipUnless(
    RUN_RETRIEVER_INTEGRATION_TESTS,
    "Set RUN_RETRIEVER_INTEGRATION_TESTS=1; this test loads the real BGE model.",
)
class RealBGERetrieverSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.embedding_model = create_embedding_model()
        model_name = str(
            getattr(cls.embedding_model, "model_name", "BAAI/bge-small-zh-v1.5")
        )
        with patch.dict(
            os.environ,
            {
                "EMBEDDING_PROVIDER": "huggingface",
                "EMBEDDING_MODEL_NAME": model_name,
            },
            clear=False,
        ):
            cls.settings = VectorStoreSettings(_env_file=None)

    def test_real_bge_similarity_and_mmr_smoke(self) -> None:
        with temporary_directory() as directory:
            store = create_chroma_store(
                self.embedding_model,
                self.settings,
                persist_directory=directory,
                collection_name="rag-step7-real-bge",
            )
            try:
                documents = make_documents()
                store.add_validated_documents(documents)
                similarity = create_retriever(
                    store,
                    search_type="similarity",
                    top_k=3,
                ).invoke("Python 能做什么？")
                mmr = create_retriever(
                    store,
                    search_type="mmr",
                    top_k=3,
                    fetch_k=6,
                    lambda_mult=0.5,
                ).invoke("Python 能做什么？")

                self.assertEqual(len(similarity), 3)
                self.assertEqual(len(mmr), 3)
                self.assertIn("Python", similarity[0].page_content)
                self.assertTrue(
                    all(isinstance(document, Document) for document in mmr)
                )
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
