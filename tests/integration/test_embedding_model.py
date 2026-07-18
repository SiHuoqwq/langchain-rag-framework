"""Opt-in smoke tests that download and execute the real Embedding model."""

import math
import os
import tempfile
import unittest
from pathlib import Path

from rag.config.settings import EmbeddingSettings
from rag.document_loaders import load_documents
from rag.embeddings import (
    EmbeddingInputTooLongError,
    create_embedding_model,
    inspect_embedding_input_lengths,
    validate_embedding_inputs,
)
from rag.preprocessing import preprocess_documents
from rag.text_splitters import split_documents


RUN_INTEGRATION_TESTS = os.getenv("RUN_EMBEDDING_INTEGRATION_TESTS") == "1"


@unittest.skipUnless(
    RUN_INTEGRATION_TESTS,
    "Set RUN_EMBEDDING_INTEGRATION_TESTS=1; first run downloads the model.",
)
class RealEmbeddingModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = EmbeddingSettings()
        cls.model = create_embedding_model(cls.settings)

    def test_real_model_vectors_and_normalization(self) -> None:
        texts = [
            "Python 是一种编程语言",
            "Python can be used for software development",
            "中英 mixed language 文本",
        ]

        document_vectors = self.model.embed_documents(texts)
        query_vector = self.model.embed_query("如何使用 Python 开发软件？")

        self.assertIsInstance(document_vectors, list)
        self.assertTrue(all(isinstance(vector, list) for vector in document_vectors))
        self.assertIsInstance(query_vector, list)
        dimensions = {len(vector) for vector in [*document_vectors, query_vector]}
        self.assertEqual(len(dimensions), 1)
        self.assertGreater(next(iter(dimensions)), 0)
        if self.settings.embedding_model_name == "BAAI/bge-small-zh-v1.5":
            self.assertEqual(next(iter(dimensions)), 512)

        for vector in [*document_vectors, query_vector]:
            self.assertTrue(all(math.isfinite(value) for value in vector))
            norm = math.sqrt(sum(value * value for value in vector))
            self.assertAlmostEqual(norm, 1.0, places=4)

    def test_related_texts_are_more_similar_than_unrelated_text(self) -> None:
        vectors = self.model.embed_documents(
            [
                "Python 是一种编程语言",
                "Python 可以用于软件开发",
                "今天的天气适合去公园散步",
            ]
        )

        related_similarity = self._dot(vectors[0], vectors[1])
        unrelated_similarity = self._dot(vectors[0], vectors[2])
        self.assertGreater(related_similarity, unrelated_similarity)

    def test_real_tokenizer_reports_chinese_1000_character_truncation(self) -> None:
        texts = [
            "中" * 1000,
            "Python embedding diagnostics. " * 40,
            "中文 mixed English token diagnostics. " * 30,
        ]

        reports = inspect_embedding_input_lengths(texts, self.model)

        self.assertEqual(len(reports), 3)
        self.assertTrue(all(report.max_seq_length > 0 for report in reports))
        if self.settings.embedding_model_name == "BAAI/bge-small-zh-v1.5":
            self.assertTrue(reports[0].may_be_truncated)

    def test_full_ingestion_flow_validates_before_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            paths = {
                "chinese": root / "chinese.txt",
                "english": root / "english.txt",
                "mixed": root / "mixed.md",
            }
            paths["chinese"].write_text("中" * 1000, encoding="utf-8")
            paths["english"].write_text(
                "Python software development and retrieval systems. " * 18,
                encoding="utf-8",
            )
            paths["mixed"].write_text(
                "中文 mixed English embedding validation content. " * 18,
                encoding="utf-8",
            )

            documents = [
                document
                for path in paths.values()
                for document in load_documents(path)
            ]
            original_snapshots = [
                (document.page_content, dict(document.metadata))
                for document in documents
            ]

            preprocessing_result = preprocess_documents(documents)
            chunks = split_documents(preprocessing_result.accepted_documents)
            validation_result = validate_embedding_inputs(chunks, self.model)
            vectors = self.model.embed_documents(
                [document.page_content for document in validation_result.valid_documents]
            )

            self.assertEqual(validation_result.oversized_documents, [])
            self.assertLessEqual(
                validation_result.observed_max_token_length,
                validation_result.max_token_length,
            )
            self.assertTrue(chunks)
            self.assertTrue(all(len(chunk.page_content) <= 450 for chunk in chunks))

            for chunk in chunks:
                self.assertIn("source", chunk.metadata)
                self.assertIn("file_type", chunk.metadata)
                self.assertIs(chunk.metadata["preprocessed"], True)
                self.assertIsInstance(chunk.metadata["chunk_index"], int)
                self.assertIsInstance(chunk.metadata["start_index"], int)

            for path in paths.values():
                resolved_source = str(path.resolve())
                source_chunks = [
                    chunk
                    for chunk in chunks
                    if chunk.metadata["source"] == resolved_source
                ]
                self.assertTrue(source_chunks)
                self.assertEqual(
                    [chunk.metadata["chunk_index"] for chunk in source_chunks],
                    list(range(len(source_chunks))),
                )

            self.assertEqual(len(vectors), len(chunks))
            self.assertTrue(all(len(vector) == 512 for vector in vectors))
            self.assertTrue(
                all(
                    math.isfinite(value)
                    for vector in vectors
                    for value in vector
                )
            )
            for document, (content, metadata) in zip(
                documents,
                original_snapshots,
            ):
                self.assertEqual(document.page_content, content)
                self.assertEqual(document.metadata, metadata)

    def test_oversized_chunk_fails_before_embedding(self) -> None:
        class TrackingEmbeddingModel:
            def __init__(self, real_model) -> None:
                self.client = getattr(real_model, "client", None) or getattr(
                    real_model,
                    "_client",
                )
                self.real_model = real_model
                self.embed_documents_call_count = 0

            def embed_documents(self, texts):
                self.embed_documents_call_count += 1
                return self.real_model.embed_documents(texts)

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "oversized.txt"
            path.write_text("超" * 1000, encoding="utf-8")
            documents = load_documents(path)
            preprocessing_result = preprocess_documents(documents)
            chunks = split_documents(
                preprocessing_result.accepted_documents,
                chunk_size=1000,
                chunk_overlap=200,
            )
            tracking_model = TrackingEmbeddingModel(self.model)

            with self.assertRaises(EmbeddingInputTooLongError) as context:
                validate_embedding_inputs(chunks, tracking_model)

            self.assertEqual(tracking_model.embed_documents_call_count, 0)
            oversized = context.exception.result.oversized_documents[0]
            self.assertEqual(oversized.source, str(path.resolve()))
            self.assertGreater(oversized.token_length, oversized.max_token_length)
            self.assertEqual(oversized.chunk_index, 0)

    @staticmethod
    def _dot(left: list[float], right: list[float]) -> float:
        return sum(left_value * right_value for left_value, right_value in zip(left, right))


if __name__ == "__main__":
    unittest.main()
