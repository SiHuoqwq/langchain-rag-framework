"""Network-free tests for Retriever configuration and search behavior."""

import copy
import math
import os
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ValidationError

from rag.config.settings import RetrieverSettings
from rag.retrievers import (
    COSINE_DISTANCE_SCORE_TYPE,
    create_retriever,
    search_with_scores,
)


class FakeCollection:
    metadata = {"hnsw:space": "cosine"}


class FakeVectorStore:
    def __init__(self) -> None:
        self._collection = FakeCollection()
        self.documents = [
            Document(
                page_content="Python document",
                metadata={
                    "source": "python.txt",
                    "file_type": "txt",
                    "page": 0,
                    "chunk_index": 0,
                    "start_index": 0,
                },
            )
        ]
        self.score_results = [(self.documents[0], 0.1)]
        self.similarity_calls: list[tuple[str, dict]] = []
        self.score_calls: list[tuple[str, dict]] = []
        self.relevance_calls: list[tuple[str, dict]] = []
        self.mmr_calls: list[tuple[str, dict]] = []

    def similarity_search(self, query: str, **kwargs):
        self.similarity_calls.append((query, kwargs))
        return self.documents[: kwargs["k"]]

    def similarity_search_with_score(self, query: str, **kwargs):
        self.score_calls.append((query, kwargs))
        return list(self.score_results[: kwargs["k"]])

    def similarity_search_with_relevance_scores(self, query: str, **kwargs):
        self.relevance_calls.append((query, kwargs))
        return [(document, 0.9) for document, _ in self.score_results[: kwargs["k"]]]

    def max_marginal_relevance_search(self, query: str, **kwargs):
        self.mmr_calls.append((query, kwargs))
        return self.documents[: kwargs["k"]]


@patch.dict(os.environ, {}, clear=True)
class RetrieverSettingsTests(unittest.TestCase):
    def test_defaults_and_empty_max_distance(self) -> None:
        defaults = RetrieverSettings(_env_file=None)
        empty_threshold = RetrieverSettings(
            retriever_max_distance="   ",
            _env_file=None,
        )

        self.assertEqual(defaults.retriever_search_type, "similarity")
        self.assertEqual(defaults.retriever_top_k, 4)
        self.assertEqual(defaults.retriever_fetch_k, 20)
        self.assertEqual(defaults.retriever_mmr_lambda_mult, 0.5)
        self.assertIsNone(defaults.retriever_max_distance)
        self.assertIsNone(empty_threshold.retriever_max_distance)

    def test_environment_values_are_parsed(self) -> None:
        with patch.dict(
            os.environ,
            {
                "RETRIEVER_SEARCH_TYPE": "MMR",
                "RETRIEVER_TOP_K": "3",
                "RETRIEVER_FETCH_K": "10",
                "RETRIEVER_MMR_LAMBDA_MULT": "0.25",
                "RETRIEVER_MAX_DISTANCE": "",
            },
            clear=True,
        ):
            settings = RetrieverSettings(_env_file=None)

        self.assertEqual(settings.retriever_search_type, "mmr")
        self.assertEqual(settings.retriever_top_k, 3)
        self.assertEqual(settings.retriever_fetch_k, 10)
        self.assertEqual(settings.retriever_mmr_lambda_mult, 0.25)

    def test_invalid_configuration_fails_fast(self) -> None:
        invalid_configurations = (
            {"retriever_search_type": "hybrid"},
            {"retriever_top_k": 0},
            {"retriever_fetch_k": -1},
            {"retriever_top_k": True},
            {"retriever_mmr_lambda_mult": -0.1},
            {"retriever_mmr_lambda_mult": 1.1},
            {"retriever_max_distance": -0.1},
            {"retriever_max_distance": 2.1},
            {
                "retriever_search_type": "mmr",
                "retriever_top_k": 5,
                "retriever_fetch_k": 4,
            },
            {
                "retriever_search_type": "mmr",
                "retriever_max_distance": 0.5,
            },
        )
        for configuration in invalid_configurations:
            with self.subTest(configuration=configuration):
                with self.assertRaises(ValidationError):
                    RetrieverSettings(_env_file=None, **configuration)


@patch.dict(os.environ, {}, clear=True)
class RetrieverFactoryTests(unittest.TestCase):
    def test_similarity_retriever_is_runnable_and_passes_parameters(self) -> None:
        store = FakeVectorStore()
        metadata_filter = {"source": "python.txt"}
        original_filter = copy.deepcopy(metadata_filter)

        retriever = create_retriever(
            store,
            search_type="similarity",
            top_k=2,
            metadata_filter=metadata_filter,
        )
        documents = retriever.invoke("Python 能做什么")

        self.assertIsInstance(retriever, BaseRetriever)
        self.assertEqual(documents, store.documents)
        self.assertEqual(
            store.similarity_calls,
            [("Python 能做什么", {"k": 2, "filter": original_filter})],
        )
        self.assertEqual(metadata_filter, original_filter)
        self.assertIsNot(
            retriever.search_kwargs["filter"],
            metadata_filter,
        )

    def test_mmr_retriever_passes_independent_parameters(self) -> None:
        store = FakeVectorStore()

        retriever = create_retriever(
            store,
            search_type="mmr",
            top_k=3,
            fetch_k=9,
            lambda_mult=0.25,
            metadata_filter={"file_type": "txt"},
        )
        retriever.invoke("programming")

        self.assertEqual(
            store.mmr_calls,
            [
                (
                    "programming",
                    {
                        "k": 3,
                        "filter": {"file_type": "txt"},
                        "fetch_k": 9,
                        "lambda_mult": 0.25,
                    },
                )
            ],
        )

    def test_threshold_similarity_retriever_filters_by_distance(self) -> None:
        store = FakeVectorStore()
        rejected = Document(page_content="unrelated", metadata={"source": "x"})
        store.score_results = [(store.documents[0], 0.1), (rejected, 0.8)]
        settings = RetrieverSettings(retriever_top_k=2, _env_file=None)

        retriever = create_retriever(store, settings, max_distance=0.2)
        documents = retriever.invoke("Python")

        self.assertEqual(documents, [store.documents[0]])
        self.assertEqual(len(store.score_calls), 1)
        self.assertEqual(store.similarity_calls, [])
        self.assertEqual(store.relevance_calls, [])

    def test_distance_threshold_boundary_and_standard_relevance_path_is_not_used(self) -> None:
        store = FakeVectorStore()
        documents = [
            Document(page_content=f"doc-{distance}", metadata={"source": str(distance)})
            for distance in (0.10, 0.35, 0.80)
        ]
        store.score_results = list(zip(documents, (0.10, 0.35, 0.80)))

        result = search_with_scores(store, "query", top_k=3, max_distance=0.35)

        self.assertEqual([item.score for item in result.items], [0.10, 0.35])
        self.assertEqual(store.relevance_calls, [])
        self.assertEqual(len(store.score_calls), 1)

    def test_invalid_direct_parameters_and_empty_query_are_rejected(self) -> None:
        store = FakeVectorStore()
        invalid_calls = (
            {"search_type": "hybrid"},
            {"top_k": 0},
            {"search_type": "mmr", "top_k": 5, "fetch_k": 4},
            {"search_type": "mmr", "lambda_mult": -0.1},
        )
        for kwargs in invalid_calls:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    create_retriever(store, **kwargs)

        retriever = create_retriever(store)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            retriever.invoke("   ")

    @patch("rag.embeddings.create_embedding_model")
    @patch("rag.vectorstores.create_chroma_store")
    def test_factory_does_not_create_embedding_or_chroma(
        self,
        chroma_factory,
        embedding_factory,
    ) -> None:
        create_retriever(FakeVectorStore())

        chroma_factory.assert_not_called()
        embedding_factory.assert_not_called()


class ScoreAwareSearchTests(unittest.TestCase):
    @patch("builtins.print")
    def test_sorts_cosine_distance_and_assigns_rank_without_logging(
        self,
        print_mock,
    ) -> None:
        store = FakeVectorStore()
        documents = [
            Document(
                page_content=f"document-{index}",
                metadata={
                    "source": f"source-{index}",
                    "page": index,
                    "chunk_index": index,
                    "start_index": index * 10,
                },
            )
            for index in range(3)
        ]
        store.score_results = [
            (documents[0], 1.2),
            (documents[1], 0.1),
            (documents[2], 0.5),
        ]
        snapshots = [
            (document.page_content, copy.deepcopy(document.metadata))
            for document in documents
        ]

        result = search_with_scores(store, "private query", top_k=3)

        self.assertEqual(result.score_type, COSINE_DISTANCE_SCORE_TYPE)
        self.assertEqual(result.requested_k, 3)
        self.assertEqual(result.returned_count, 3)
        self.assertEqual([item.score for item in result.items], [0.1, 0.5, 1.2])
        self.assertEqual([item.rank for item in result.items], [1, 2, 3])
        self.assertEqual(result.items[0].source, "source-1")
        self.assertEqual(result.items[0].page, 1)
        self.assertEqual(result.items[0].chunk_index, 1)
        self.assertEqual(result.items[0].start_index, 10)
        print_mock.assert_not_called()
        for document, (content, metadata) in zip(documents, snapshots):
            self.assertEqual(document.page_content, content)
            self.assertEqual(document.metadata, metadata)

    def test_max_distance_filters_without_backfilling_and_can_return_empty(self) -> None:
        store = FakeVectorStore()
        store.score_results = [(store.documents[0], 0.4)]

        filtered = search_with_scores(
            store,
            "Python",
            top_k=4,
            max_distance=0.3,
        )

        self.assertEqual(filtered.items, [])
        self.assertEqual(filtered.returned_count, 0)
        self.assertEqual(filtered.requested_k, 4)

    def test_empty_collection_returns_empty_result(self) -> None:
        store = FakeVectorStore()
        store.score_results = []

        result = search_with_scores(store, "Python", top_k=4)

        self.assertEqual(result.items, [])
        self.assertEqual(result.returned_count, 0)

    def test_metadata_filters_are_copied_for_source_file_type_and_page(self) -> None:
        for metadata_filter in (
            {"source": "manual.pdf"},
            {"file_type": "pdf"},
            {"page": 2},
        ):
            with self.subTest(metadata_filter=metadata_filter):
                store = FakeVectorStore()
                original = copy.deepcopy(metadata_filter)

                search_with_scores(
                    store,
                    "query",
                    metadata_filter=metadata_filter,
                )

                self.assertEqual(metadata_filter, original)
                self.assertEqual(store.score_calls[0][1]["filter"], original)
                self.assertIsNot(
                    store.score_calls[0][1]["filter"],
                    metadata_filter,
                )

    def test_invalid_query_max_distance_filter_and_score_are_rejected(self) -> None:
        store = FakeVectorStore()
        for query in ("", "   ", None):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    search_with_scores(store, query)

        for threshold in (-0.1, 2.1, math.nan, True, "0.5"):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    search_with_scores(
                        store,
                        "query",
                        max_distance=threshold,
                    )

        for metadata_filter in (
            {},
            {"source": "a", "page": 1},
            {"page": {"$contains": 1}},
            ["invalid"],
        ):
            with self.subTest(metadata_filter=metadata_filter):
                with self.assertRaises(ValueError):
                    search_with_scores(
                        store,
                        "query",
                        metadata_filter=metadata_filter,
                    )

        store.score_results = [(store.documents[0], math.inf)]
        with self.assertRaisesRegex(ValueError, "NaN or Infinity"):
            search_with_scores(store, "query")


if __name__ == "__main__":
    unittest.main()
