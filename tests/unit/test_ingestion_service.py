"""Network-free tests for safe IngestionService orchestration."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.config.settings import TextSplitterSettings
from rag.preprocessing.models import PreprocessingResult
from rag.services import (
    IngestionService,
    IngestionServiceError,
    IngestionStatus,
)
from rag.vectorstores import VectorStoreWriteResult


class FakeEmbedding(Embeddings):
    model_name = "fake-ingestion-model"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class FakeVectorStore:
    def __init__(self, old_ids: list[str] | None = None) -> None:
        self.old_ids = old_ids or []
        self.add_calls: list[list[Document]] = []
        self.delete_calls: list[list[str]] = []
        self.filter_calls: list[dict] = []
        self.events: list[str] = []
        self.write_result = VectorStoreWriteResult(
            attempted_count=1,
            written_count=1,
            ids=["new-id"],
        )
        self.write_error: Exception | None = None

    def get_ids_by_filter(self, metadata_filter: dict) -> list[str]:
        self.events.append("get_ids")
        self.filter_calls.append(copy.deepcopy(metadata_filter))
        return list(self.old_ids)

    def add_validated_documents(
        self,
        documents: list[Document],
    ) -> VectorStoreWriteResult:
        self.events.append("add")
        self.add_calls.append(documents)
        if self.write_error is not None:
            raise self.write_error
        return self.write_result

    def delete(self, ids: list[str]) -> None:
        self.events.append("delete")
        self.delete_calls.append(list(ids))


def source_document(content: str = "valid content") -> Document:
    return Document(
        page_content=content,
        metadata={
            "source": "D:/knowledge/manual.txt",
            "file_type": "txt",
            "page": 0,
        },
    )


class IngestionServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = FakeVectorStore(old_ids=["old-id", "new-id"])
        self.service = IngestionService(
            embedding_model=FakeEmbedding(),
            vector_store=self.store,
            settings=TextSplitterSettings(
                text_splitter_chunk_size=100,
                text_splitter_chunk_overlap=10,
                _env_file=None,
            ),
        )

    def _patch_pipeline(self, *, accepted: list[Document] | None = None):
        accepted = accepted if accepted is not None else [source_document()]
        return (
            patch(
                "rag.services.ingestion_service.load_documents",
                return_value=[source_document()],
            ),
            patch(
                "rag.services.ingestion_service.preprocess_documents",
                return_value=PreprocessingResult(
                    accepted_documents=accepted,
                    rejected_documents=[],
                ),
            ),
            patch(
                "rag.services.ingestion_service.split_documents",
                return_value=[
                    Document(
                        page_content="valid chunk",
                        metadata={
                            "source": "D:/knowledge/manual.txt",
                            "file_type": "txt",
                            "page": 0,
                            "chunk_index": 0,
                            "start_index": 0,
                        },
                    )
                ],
            ),
            patch("rag.services.ingestion_service.validate_embedding_inputs"),
        )

    def test_pipeline_order_and_document_key_without_mutating_original(self) -> None:
        original = source_document()
        original_snapshot = (original.page_content, copy.deepcopy(original.metadata))
        events: list[str] = []
        patches = self._patch_pipeline(accepted=[original])
        with patches[0] as loader, patches[1] as preprocessor, patches[2] as splitter, patches[3] as validator:
            loader.side_effect = lambda path: events.append("load") or [original]
            preprocessor.side_effect = (
                lambda documents: events.append("preprocess")
                or PreprocessingResult(documents, [])
            )
            splitter.side_effect = (
                lambda documents, settings=None: events.append("split")
                or [
                    Document(
                        page_content="valid chunk",
                        metadata={
                            "source": "D:/knowledge/manual.txt",
                            "file_type": "txt",
                            "page": 0,
                            "chunk_index": 0,
                            "start_index": 0,
                        },
                    )
                ]
            )
            validator.side_effect = lambda documents, model: events.append("validate")

            result = self.service.ingest_file(
                "D:/knowledge/manual.txt",
                document_key="manuals/manual.txt",
            )

        self.assertEqual(events, ["load", "preprocess", "split", "validate"])
        self.assertEqual(self.store.events, ["get_ids", "add", "delete"])
        self.assertEqual(self.store.filter_calls, [{"document_key": "manuals/manual.txt"}])
        self.assertEqual(self.store.delete_calls, [["old-id"]])
        self.assertEqual(result.status, IngestionStatus.SUCCESS.value)
        self.assertEqual(result.loaded_document_count, 1)
        self.assertEqual(result.accepted_document_count, 1)
        self.assertEqual(result.chunk_count, 1)
        self.assertEqual(result.written_count, 1)
        self.assertEqual(result.ids, ["new-id"])
        self.assertEqual(result.stale_deleted_count, 1)
        written_metadata = self.store.add_calls[0][0].metadata
        self.assertEqual(written_metadata["document_key"], "manuals/manual.txt")
        self.assertEqual((original.page_content, original.metadata), original_snapshot)

    def test_document_lifecycle_metadata_is_copied_to_every_chunk(self) -> None:
        patches = self._patch_pipeline()
        lifecycle = {
            "original_filename": "Manual.txt",
            "file_size": 123,
            "created_at": "2026-07-26T01:02:03+00:00",
            "updated_at": "2026-07-26T02:03:04+00:00",
            "status": "ready",
        }
        with patches[0], patches[1], patches[2], patches[3]:
            self.service.ingest_file(
                "D:/knowledge/manual.txt",
                document_key="uploads/manual.txt",
                document_metadata=lifecycle,
            )

        written = self.store.add_calls[0][0]
        self.assertEqual(written.metadata["document_key"], "uploads/manual.txt")
        for key, value in lifecycle.items():
            self.assertEqual(written.metadata[key], value)

    def test_rejected_documents_never_reach_splitter_or_vectorstore(self) -> None:
        patches = self._patch_pipeline(accepted=[])
        with patches[0], patches[1], patches[2] as splitter, patches[3] as validator:
            result = self.service.ingest_file("D:/knowledge/empty.txt")

        splitter.assert_not_called()
        validator.assert_not_called()
        self.assertEqual(self.store.add_calls, [])
        self.assertEqual(self.store.delete_calls, [])
        self.assertEqual(result.status, IngestionStatus.REJECTED.value)
        self.assertEqual(result.written_count, 0)

    def test_new_write_failure_never_deletes_old_ids_and_preserves_cause(self) -> None:
        self.store.write_error = RuntimeError("embedding write failed")
        patches = self._patch_pipeline()
        with patches[0], patches[1], patches[2], patches[3]:
            with self.assertRaises(IngestionServiceError) as context:
                self.service.ingest_file(
                    "D:/knowledge/manual.txt",
                    document_key="manuals/manual.txt",
                )

        self.assertIsInstance(context.exception.__cause__, RuntimeError)
        self.assertEqual(self.store.events, ["get_ids", "add"])
        self.assertEqual(self.store.delete_calls, [])

    def test_embedding_input_validation_failure_never_reaches_vectorstore(self) -> None:
        patches = self._patch_pipeline()
        with patches[0], patches[1], patches[2], patches[3] as validator:
            validator.side_effect = ValueError("Chunk exceeds model token limit")
            with self.assertRaises(IngestionServiceError) as context:
                self.service.ingest_file("D:/knowledge/too-large.txt")

        self.assertIsInstance(context.exception.__cause__, ValueError)
        self.assertEqual(self.store.events, ["get_ids"])
        self.assertEqual(self.store.add_calls, [])
        self.assertEqual(self.store.delete_calls, [])

    def test_replace_existing_false_does_not_query_or_delete_old_ids(self) -> None:
        patches = self._patch_pipeline()
        with patches[0], patches[1], patches[2], patches[3]:
            result = self.service.ingest_file(
                "D:/knowledge/manual.txt",
                document_key="manuals/manual.txt",
                replace_existing=False,
            )

        self.assertEqual(self.store.events, ["add"])
        self.assertEqual(result.stale_deleted_count, 0)

    def test_empty_valid_content_preserves_old_version(self) -> None:
        patches = self._patch_pipeline(accepted=[])
        with patches[0], patches[1], patches[2], patches[3]:
            result = self.service.ingest_file(
                "D:/knowledge/manual.txt",
                document_key="manuals/manual.txt",
            )

        self.assertEqual(result.status, IngestionStatus.REJECTED.value)
        self.assertEqual(self.store.events, ["get_ids"])
        self.assertEqual(self.store.delete_calls, [])

    def test_batch_continue_on_error_and_fast_fail(self) -> None:
        with patch.object(
            self.service,
            "ingest_file",
            side_effect=[RuntimeError("first failed"), "sentinel"],
        ) as ingest:
            results = self.service.ingest_files(
                ["first.txt", "second.txt"],
                continue_on_error=True,
            )
        self.assertEqual(results[0].status, IngestionStatus.FAILED.value)
        self.assertIn("RuntimeError", results[0].error or "")
        self.assertEqual(results[1], "sentinel")
        self.assertEqual(ingest.call_count, 2)

        with patch.object(self.service, "ingest_file", side_effect=RuntimeError("stop")):
            with self.assertRaises(RuntimeError):
                self.service.ingest_files(["first.txt"], continue_on_error=False)

    def test_invalid_document_key_and_replace_flag_fail_fast(self) -> None:
        with self.assertRaises(ValueError):
            self.service.ingest_file("manual.txt", document_key="   ")
        with self.assertRaises(TypeError):
            self.service.ingest_file("manual.txt", replace_existing="yes")

    def test_default_document_key_is_normalized_absolute_path(self) -> None:
        patches = self._patch_pipeline()
        relative_path = "manual.txt"
        expected_path = str(Path(relative_path).expanduser().resolve())
        with patches[0], patches[1], patches[2], patches[3]:
            result = self.service.ingest_file(relative_path)

        self.assertEqual(result.document_key, expected_path)
        self.assertEqual(self.store.filter_calls, [{"document_key": expected_path}])

    def test_result_repr_does_not_include_document_body(self) -> None:
        patches = self._patch_pipeline()
        with patches[0], patches[1], patches[2], patches[3]:
            result = self.service.ingest_file("D:/knowledge/manual.txt")
        self.assertNotIn("valid chunk", repr(result))


if __name__ == "__main__":
    unittest.main()
