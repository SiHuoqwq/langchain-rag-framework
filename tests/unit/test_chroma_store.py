"""Network-free tests for deterministic persistent Chroma integration."""

import copy
from datetime import date, datetime, timezone
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pydantic import ValidationError

from rag.config.settings import (
    PROJECT_ROOT,
    ChromaSettings,
    VectorStoreSettings,
)
from rag.embeddings import EmbeddingInputTooLongError
from rag.vectorstores import (
    ChromaStoreClosedError,
    ChromaStoreInitializationError,
    ChromaStoreWriteError,
    ChunkIdGenerationError,
    DuplicateChunkIdError,
    EmbeddingModelMismatchError,
    MetadataSanitizationError,
    create_chroma_store,
    generate_chunk_id,
    sanitize_metadata,
)


class FakeTokenizer:
    def __call__(self, text, **kwargs):
        del kwargs
        return {"input_ids": [101, *range(len(text)), 102]}


class FakeClientModel:
    tokenizer = FakeTokenizer()
    max_seq_length = 512


class FakeEmbeddingModel(Embeddings):
    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        query_dimension: int = 3,
        document_dimension: int | None = None,
        document_value: float = 1.0,
    ) -> None:
        self.model_name = model_name
        self.query_dimension = query_dimension
        self.document_dimension = document_dimension or query_dimension
        self.document_value = document_value
        self.client = FakeClientModel()
        self.embed_query_calls = 0
        self.embed_documents_calls = 0

    def embed_query(self, text: str) -> list[float]:
        del text
        self.embed_query_calls += 1
        return [1.0] * self.query_dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embed_documents_calls += 1
        return [
            [self.document_value] * self.document_dimension
            for _ in texts
        ]


class FakeSystem:
    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


class FakeClient:
    def __init__(self) -> None:
        self._system = FakeSystem()
        self.cache_cleared = False

    def clear_system_cache(self) -> None:
        self.cache_cleared = True


class FakeCollection:
    def __init__(self, metadata) -> None:
        self.metadata = dict(metadata)
        self.records: dict[str, dict] = {}
        self.upsert_call_count = 0
        self.last_get_where = None

    def upsert(self, *, ids, documents, metadatas, embeddings) -> None:
        self.upsert_call_count += 1
        for chunk_id, content, metadata, embedding in zip(
            ids,
            documents,
            metadatas,
            embeddings,
            strict=True,
        ):
            self.records[chunk_id] = {
                "document": content,
                "metadata": metadata,
                "embedding": embedding,
            }

    def delete(self, *, ids) -> None:
        for chunk_id in ids:
            self.records.pop(chunk_id, None)

    def get(self, *, where=None, include):
        self.last_get_where = copy.deepcopy(where)
        matching = [
            (chunk_id, record)
            for chunk_id, record in self.records.items()
            if where is None or all(
                record["metadata"].get(field) == expected
                for field, expected in where.items()
            )
        ]
        result = {
            "ids": [chunk_id for chunk_id, _ in matching],
        }
        if "metadatas" in include:
            result["metadatas"] = [
                record["metadata"] for _, record in matching
            ]
        if "documents" in include:
            result["documents"] = [
                record["document"] for _, record in matching
            ]
        return result

    def count(self) -> int:
        return len(self.records)


class FakeChroma:
    def __init__(self, *, collection_metadata, metadata_override=None, **kwargs) -> None:
        del kwargs
        self._collection = FakeCollection(
            metadata_override
            if metadata_override is not None
            else collection_metadata
        )
        self._client = FakeClient()

    def similarity_search(self, query: str, k: int):
        return [Document(page_content=query, metadata={"k": k})]


def make_document(
    content: str = "Python 是一种编程语言。",
    **metadata_overrides,
) -> Document:
    metadata = {
        "source": "D:/knowledge/manual.pdf",
        "file_type": "pdf",
        "page": 0,
        "chunk_index": 0,
        "start_index": 0,
        "original_length": 100,
        "cleaned_length": 90,
        "preprocessed": True,
    }
    metadata.update(metadata_overrides)
    return Document(page_content=content, metadata=metadata)


@patch.dict(os.environ, {}, clear=True)
class ChromaSettingsTests(unittest.TestCase):
    def test_defaults_and_relative_paths_are_project_root_based(self) -> None:
        defaults = ChromaSettings(_env_file=None)
        relative = ChromaSettings(
            chroma_persist_directory="custom/chroma",
            _env_file=None,
        )

        self.assertEqual(
            defaults.chroma_persist_directory,
            (PROJECT_ROOT / "data/chroma").resolve(),
        )
        self.assertEqual(defaults.chroma_collection_name, "rag_documents")
        self.assertEqual(defaults.chroma_distance_function, "cosine")
        self.assertEqual(
            relative.chroma_persist_directory,
            (PROJECT_ROOT / "custom/chroma").resolve(),
        )

    def test_environment_overrides_persistence_and_collection(self) -> None:
        with patch.dict(
            os.environ,
            {
                "CHROMA_PERSIST_DIRECTORY": "env/chroma",
                "CHROMA_COLLECTION_NAME": "environment_collection",
                "CHROMA_DISTANCE_FUNCTION": "COSINE",
            },
            clear=True,
        ):
            settings = ChromaSettings(_env_file=None)

        self.assertEqual(
            settings.chroma_persist_directory,
            (PROJECT_ROOT / "env/chroma").resolve(),
        )
        self.assertEqual(settings.chroma_collection_name, "environment_collection")
        self.assertEqual(settings.chroma_distance_function, "cosine")

    def test_invalid_configuration_fails_fast(self) -> None:
        invalid_configurations = (
            {"chroma_persist_directory": ""},
            {"chroma_collection_name": "   "},
            {"chroma_distance_function": "l2"},
            {"chroma_distance_function": 123},
        )
        for configuration in invalid_configurations:
            with self.subTest(configuration=configuration):
                with self.assertRaises(ValidationError):
                    ChromaSettings(_env_file=None, **configuration)


class ChunkIdTests(unittest.TestCase):
    def test_same_chunk_produces_the_same_opaque_id(self) -> None:
        document = make_document()

        first = generate_chunk_id(document)
        second = generate_chunk_id(copy.deepcopy(document))

        self.assertEqual(first, second)
        self.assertEqual(
            first,
            "chunk-2f48499edb6ead04fd4cb6d5ec0f9df1"
            "c1996a29672394b80da92f8e7e44b26f",
        )
        self.assertRegex(first, r"^chunk-[0-9a-f]{64}$")
        self.assertNotIn(document.metadata["source"], first)
        self.assertNotIn(document.page_content, first)

    def test_page_chunk_position_and_content_change_the_id(self) -> None:
        baseline = generate_chunk_id(make_document())

        variants = {
            generate_chunk_id(make_document(page=1)),
            generate_chunk_id(make_document(chunk_index=1)),
            generate_chunk_id(make_document(start_index=10)),
            generate_chunk_id(make_document(content="内容已改变")),
        }

        self.assertEqual(len(variants), 4)
        self.assertNotIn(baseline, variants)

    def test_missing_or_invalid_identity_metadata_is_rejected(self) -> None:
        missing = make_document()
        del missing.metadata["chunk_index"]

        with self.assertRaisesRegex(ChunkIdGenerationError, "chunk_index"):
            generate_chunk_id(missing)
        with self.assertRaisesRegex(ChunkIdGenerationError, "start_index"):
            generate_chunk_id(make_document(start_index=-1))


class MetadataSanitizationTests(unittest.TestCase):
    def test_preserves_core_scalars_and_normalizes_explicit_types(self) -> None:
        metadata = make_document().metadata
        metadata.update(
            {
                "source": Path("D:/knowledge/manual.pdf"),
                "optional": None,
                "created_at": datetime(2026, 7, 18, 9, 30, tzinfo=timezone.utc),
                "document_date": date(2026, 7, 18),
            }
        )
        original = copy.deepcopy(metadata)

        sanitized = sanitize_metadata(metadata)

        for core_field in (
            "source",
            "file_type",
            "page",
            "chunk_index",
            "start_index",
            "original_length",
            "cleaned_length",
            "preprocessed",
        ):
            self.assertIn(core_field, sanitized)
        self.assertEqual(sanitized["source"], str(metadata["source"]))
        self.assertNotIn("optional", sanitized)
        self.assertEqual(sanitized["created_at"], "2026-07-18T09:30:00+00:00")
        self.assertEqual(sanitized["document_date"], "2026-07-18")
        self.assertEqual(metadata, original)

    def test_complex_metadata_names_the_unsupported_field(self) -> None:
        for value in (["tag"], {"nested": True}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    MetadataSanitizationError,
                    "complex_field",
                ):
                    sanitize_metadata({"complex_field": value})

    def test_nonfinite_float_is_rejected(self) -> None:
        with self.assertRaisesRegex(MetadataSanitizationError, "score"):
            sanitize_metadata({"score": math.nan})


@patch.dict(os.environ, {}, clear=True)
class ChromaStoreTests(unittest.TestCase):
    def _create_fake_store(
        self,
        temporary_directory: str,
        *,
        model: FakeEmbeddingModel | None = None,
        metadata_override=None,
    ):
        embedding_model = model or FakeEmbeddingModel()
        holder = {}

        def construct_fake_chroma(**kwargs):
            fake = FakeChroma(
                metadata_override=metadata_override,
                **kwargs,
            )
            holder["chroma"] = fake
            return fake

        settings = VectorStoreSettings(
            embedding_model_name=embedding_model.model_name,
            chroma_persist_directory=temporary_directory,
            chroma_collection_name="unit-test-collection",
            _env_file=None,
        )
        with patch(
            "rag.vectorstores.chroma_store.Chroma",
            side_effect=construct_fake_chroma,
        ) as chroma_class:
            chroma_class.assert_not_called()
            store = create_chroma_store(embedding_model, settings)
        return store, holder["chroma"], embedding_model

    def test_factory_is_lazy_and_records_embedding_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store, fake_chroma, model = self._create_fake_store(
                temporary_directory
            )

            self.assertEqual(model.embed_query_calls, 1)
            self.assertEqual(store.embedding_dimension, 3)
            self.assertEqual(
                fake_chroma._collection.metadata,
                {
                    "embedding_provider": "huggingface",
                    "embedding_model_name": model.model_name,
                    "embedding_dimension": 3,
                    "distance_function": "cosine",
                    "hnsw:space": "cosine",
                },
            )
            store.close()
            self.assertTrue(fake_chroma._client._system.stopped)
            self.assertTrue(fake_chroma._client.cache_cleared)
            with self.assertRaises(ChromaStoreClosedError):
                store.count()

    def test_add_sanitizes_metadata_and_upserts_stable_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store, fake_chroma, model = self._create_fake_store(
                temporary_directory
            )
            document = make_document(source=Path("D:/knowledge/manual.pdf"))
            snapshot = (document.page_content, copy.deepcopy(document.metadata))

            first = store.add_validated_documents([document])
            second = store.add_documents([document])

            self.assertEqual(first.attempted_count, 1)
            self.assertEqual(first.written_count, 1)
            self.assertEqual(first.ids, second.ids)
            self.assertEqual(store.count(), 1)
            self.assertEqual(fake_chroma._collection.upsert_call_count, 2)
            saved = fake_chroma._collection.records[first.ids[0]]
            self.assertEqual(saved["metadata"]["source"], str(document.metadata["source"]))
            self.assertEqual(len(saved["embedding"]), 3)
            self.assertEqual(model.embed_documents_calls, 2)
            self.assertEqual(document.page_content, snapshot[0])
            self.assertEqual(document.metadata, snapshot[1])
            store.close()

    def test_identical_duplicates_in_one_batch_are_deduplicated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store, _, _ = self._create_fake_store(temporary_directory)
            document = make_document()

            result = store.add_documents([document, copy.deepcopy(document)])

            self.assertEqual(result.attempted_count, 2)
            self.assertEqual(result.written_count, 1)
            self.assertEqual(len(result.ids), 1)
            self.assertEqual(store.count(), 1)
            store.close()

    def test_get_ids_by_filter_returns_empty_and_multiple_without_mutating_filter(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store, fake_chroma, _ = self._create_fake_store(temporary_directory)
            documents = [
                make_document(chunk_index=0, document_key="manuals/a.pdf"),
                make_document(chunk_index=1, document_key="manuals/a.pdf"),
                make_document(chunk_index=2, document_key="manuals/b.pdf"),
            ]
            write_result = store.add_documents(documents)
            metadata_filter = {"document_key": "manuals/a.pdf"}
            snapshot = copy.deepcopy(metadata_filter)

            matching_ids = store.get_ids_by_filter(metadata_filter)
            missing_ids = store.get_ids_by_filter(
                {"document_key": "manuals/missing.pdf"}
            )

            self.assertEqual(set(matching_ids), set(write_result.ids[:2]))
            self.assertEqual(missing_ids, [])
            self.assertEqual(metadata_filter, snapshot)
            self.assertEqual(
                fake_chroma._collection.last_get_where,
                {"document_key": "manuals/missing.pdf"},
            )
            store.close()

    def test_get_documents_by_filter_returns_safe_document_copies(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store, _, _ = self._create_fake_store(temporary_directory)
            first = make_document("first", document_key="uploads/guide.md")
            second = make_document(
                "second",
                document_key="uploads/other.md",
                chunk_index=1,
            )
            store.add_documents([first, second])

            filtered = store.get_documents_by_filter(
                {"document_key": "uploads/guide.md"}
            )
            all_documents = store.get_documents_by_filter()

            self.assertEqual([item.page_content for item in filtered], ["first"])
            self.assertCountEqual(
                [item.page_content for item in all_documents],
                ["first", "second"],
            )
            filtered[0].metadata["mutated"] = True
            reread = store.get_documents_by_filter(
                {"document_key": "uploads/guide.md"}
            )
            self.assertNotIn("mutated", reread[0].metadata)
            store.close()

    def test_delete_by_filter_returns_deleted_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store, _, _ = self._create_fake_store(temporary_directory)
            documents = [
                make_document(chunk_index=0, document_key="manuals/a.pdf"),
                make_document(chunk_index=1, document_key="manuals/a.pdf"),
                make_document(chunk_index=2, document_key="manuals/b.pdf"),
            ]
            write_result = store.add_documents(documents)

            deleted_ids = store.delete_by_filter(
                {"document_key": "manuals/a.pdf"}
            )

            self.assertEqual(set(deleted_ids), set(write_result.ids[:2]))
            self.assertEqual(store.count(), 1)
            self.assertEqual(
                store.get_ids_by_filter({"document_key": "manuals/a.pdf"}),
                [],
            )
            store.close()

    def test_conflicting_duplicate_ids_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store, _, _ = self._create_fake_store(temporary_directory)
            first = make_document(tag="first")
            second = make_document(tag="second")

            with self.assertRaises(DuplicateChunkIdError):
                store.add_documents([first, second])
            self.assertEqual(store.count(), 0)
            store.close()

    def test_empty_content_and_missing_metadata_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store, _, _ = self._create_fake_store(temporary_directory)

            with self.assertRaisesRegex(ValueError, "at least one"):
                store.add_documents([])
            with self.assertRaisesRegex(ValueError, "whitespace-only"):
                store.add_documents([make_document(content="   ")])
            missing = make_document()
            del missing.metadata["source"]
            with self.assertRaisesRegex(ChunkIdGenerationError, "source"):
                store.add_documents([missing])
            store.close()

    def test_oversized_input_fails_before_embedding_and_upsert(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store, fake_chroma, model = self._create_fake_store(
                temporary_directory
            )

            with self.assertRaises(EmbeddingInputTooLongError):
                store.add_documents([make_document(content="中" * 600)])

            self.assertEqual(model.embed_documents_calls, 0)
            self.assertEqual(fake_chroma._collection.upsert_call_count, 0)
            store.close()

    def test_invalid_vectors_are_rejected_before_upsert(self) -> None:
        cases = (
            FakeEmbeddingModel(query_dimension=3, document_dimension=2),
            FakeEmbeddingModel(document_value=math.nan),
        )
        for model in cases:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temporary_directory:
                store, fake_chroma, _ = self._create_fake_store(
                    temporary_directory,
                    model=model,
                )
                with self.assertRaises(ChromaStoreWriteError):
                    store.add_documents([make_document()])
                self.assertEqual(fake_chroma._collection.upsert_call_count, 0)
                store.close()

    def test_model_name_and_collection_metadata_mismatches_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            model = FakeEmbeddingModel(model_name="actual-model")
            settings = VectorStoreSettings(
                embedding_model_name="configured-model",
                chroma_persist_directory=temporary_directory,
                chroma_collection_name="unit-test-collection",
                _env_file=None,
            )
            with self.assertRaisesRegex(
                EmbeddingModelMismatchError,
                "actual-model",
            ):
                create_chroma_store(model, settings)

        with tempfile.TemporaryDirectory() as temporary_directory:
            mismatched_metadata = {
                "embedding_provider": "huggingface",
                "embedding_model_name": "other-model",
                "embedding_dimension": 512,
                "distance_function": "l2",
                "hnsw:space": "l2",
            }
            with self.assertRaises(EmbeddingModelMismatchError) as context:
                self._create_fake_store(
                    temporary_directory,
                    metadata_override=mismatched_metadata,
                )
            message = str(context.exception)
            self.assertIn("embedding_model_name", message)
            self.assertIn("embedding_dimension", message)
            self.assertIn("distance_function", message)

    def test_invalid_overrides_and_unwritable_path_fail_clearly(self) -> None:
        model = FakeEmbeddingModel()
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            create_chroma_store(model, collection_name="")
        with self.assertRaisesRegex(ValueError, "only 'cosine'"):
            create_chroma_store(model, distance_function="l2")

        with tempfile.TemporaryDirectory() as temporary_directory:
            file_path = Path(temporary_directory) / "not-a-directory"
            file_path.write_text("occupied", encoding="utf-8")
            settings = VectorStoreSettings(
                chroma_persist_directory=file_path,
                chroma_collection_name="unit-test-collection",
                _env_file=None,
            )
            with self.assertRaisesRegex(
                ChromaStoreInitializationError,
                "not writable",
            ):
                create_chroma_store(model, settings)

    def test_chroma_initialization_failure_preserves_original_cause(self) -> None:
        model = FakeEmbeddingModel()
        with tempfile.TemporaryDirectory() as temporary_directory:
            settings = VectorStoreSettings(
                chroma_persist_directory=temporary_directory,
                chroma_collection_name="unit-test-collection",
                _env_file=None,
            )
            with patch(
                "rag.vectorstores.chroma_store.Chroma",
                side_effect=RuntimeError("native initialization failed"),
            ):
                with self.assertRaises(
                    ChromaStoreInitializationError
                ) as context:
                    create_chroma_store(model, settings)

            self.assertIsInstance(context.exception.__cause__, RuntimeError)
            self.assertIn(
                "native initialization failed",
                str(context.exception.__cause__),
            )

    def test_delete_count_and_similarity_search(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store, _, _ = self._create_fake_store(temporary_directory)
            result = store.add_documents([make_document()])

            self.assertEqual(store.count(), 1)
            matches = store.similarity_search("Python", k=1)
            self.assertEqual(matches[0].page_content, "Python")
            store.delete(result.ids)
            self.assertEqual(store.count(), 0)
            with self.assertRaisesRegex(ValueError, "at least one"):
                store.delete([])
            store.close()


if __name__ == "__main__":
    unittest.main()
