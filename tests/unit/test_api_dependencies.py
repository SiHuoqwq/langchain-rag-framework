"""Tests for request-scoped API Retriever and QueryService construction."""

from types import SimpleNamespace
import unittest

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.api.dependencies import create_request_query_service
from rag.config.settings import Settings


class FakeCollection:
    metadata = {"hnsw:space": "cosine"}


class FakeSearchStore:
    def __init__(self, distance: float) -> None:
        self._collection = FakeCollection()
        self.distance = distance
        self.document = Document(
            page_content="合格知识。",
            metadata={
                "source": "guide.md",
                "document_key": "uploads/guide.md",
                "chunk_index": 0,
                "start_index": 0,
            },
        )
        self.similarity_calls: list[dict] = []
        self.mmr_calls: list[dict] = []

    def similarity_search(self, query, **kwargs):
        del query, kwargs
        return [self.document]

    def similarity_search_with_score(self, query, *, k, filter):
        self.similarity_calls.append(
            {"query": query, "k": k, "filter": filter}
        )
        return [(self.document, self.distance)]

    def max_marginal_relevance_search(self, query, **kwargs):
        self.mmr_calls.append({"query": query, **kwargs})
        return [self.document]


def settings() -> Settings:
    return Settings(
        DEEPSEEK_API_KEY="fake",
        RETRIEVER_SEARCH_TYPE="similarity",
        RETRIEVER_TOP_K=4,
        RETRIEVER_MAX_DISTANCE=0.2,
        _env_file=None,
    )


class ApiDependencyTests(unittest.TestCase):
    def test_similarity_uses_cosine_distance_and_refuses_beyond_threshold(self) -> None:
        store = FakeSearchStore(distance=0.3)
        llm_calls: list[object] = []
        runtime = SimpleNamespace(
            settings=settings(),
            vector_store=store,
            llm=RunnableLambda(
                lambda prompt: llm_calls.append(prompt)
                or AIMessage(content="must not run")
            ),
        )
        service = create_request_query_service(runtime, "similarity", 6)

        result = service.ask("无关问题")

        self.assertTrue(result.refused_due_to_no_context)
        self.assertEqual(llm_calls, [])
        self.assertEqual(store.similarity_calls[0]["k"], 6)

    def test_similarity_preserves_reliable_distance_in_source(self) -> None:
        store = FakeSearchStore(distance=0.12)
        runtime = SimpleNamespace(
            settings=settings(),
            vector_store=store,
            llm=RunnableLambda(
                lambda prompt: AIMessage(content="回答 [S1]")
            ),
        )

        result = create_request_query_service(
            runtime,
            "similarity",
            3,
        ).ask("问题")

        self.assertFalse(result.refused_due_to_no_context)
        self.assertEqual(result.sources[0].score, 0.12)

    def test_mmr_request_disables_similarity_distance_threshold(self) -> None:
        store = FakeSearchStore(distance=1.9)
        runtime = SimpleNamespace(
            settings=settings(),
            vector_store=store,
            llm=RunnableLambda(
                lambda prompt: AIMessage(content="回答 [S1]")
            ),
        )

        result = create_request_query_service(runtime, "mmr", 5).ask("问题")

        self.assertFalse(result.refused_due_to_no_context)
        self.assertEqual(result.sources[0].score, None)
        self.assertEqual(store.mmr_calls[0]["k"], 5)
        self.assertGreaterEqual(store.mmr_calls[0]["fetch_k"], 5)


if __name__ == "__main__":
    unittest.main()
