"""Network-free tests for fail-fast Embedding input validation."""

import copy
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from rag.embeddings import (
    EmbeddingInputTooLongError,
    validate_embedding_inputs,
)


class FakeTokenizer:
    def __call__(self, text, **kwargs):
        del kwargs
        return {"input_ids": [101, *range(len(text)), 102]}


class FakeClient:
    tokenizer = FakeTokenizer()
    max_seq_length = 5


class FakeEmbeddingModel:
    def __init__(self) -> None:
        self.client = FakeClient()
        self.embed_documents = Mock(return_value=[])


class EmbeddingInputValidationTests(unittest.TestCase):
    def test_returns_structured_valid_and_oversized_documents(self) -> None:
        valid_document = Document(
            page_content="ab",
            metadata={"source": "valid.txt", "chunk_index": 0},
        )
        oversized_document = Document(
            page_content="confidential-content",
            metadata={
                "source": "manual.pdf",
                "page": 3,
                "chunk_index": 2,
            },
        )
        documents = [valid_document, oversized_document]
        snapshots = [
            (document.page_content, copy.deepcopy(document.metadata))
            for document in documents
        ]

        result = validate_embedding_inputs(
            documents,
            FakeEmbeddingModel(),
            fail_on_oversized=False,
        )

        self.assertEqual(result.valid_documents, [valid_document])
        self.assertEqual(len(result.oversized_documents), 1)
        oversized = result.oversized_documents[0]
        self.assertIs(oversized.document, oversized_document)
        self.assertEqual(oversized.token_length, len("confidential-content") + 2)
        self.assertEqual(oversized.max_token_length, 5)
        self.assertEqual(oversized.source, "manual.pdf")
        self.assertEqual(oversized.page, 3)
        self.assertEqual(oversized.chunk_index, 2)
        self.assertEqual(result.max_token_length, 5)
        self.assertEqual(
            result.observed_max_token_length,
            len("confidential-content") + 2,
        )
        for document, (content, metadata) in zip(documents, snapshots):
            self.assertEqual(document.page_content, content)
            self.assertEqual(document.metadata, metadata)

    @patch("builtins.print")
    def test_default_fails_before_embedding_without_exposing_content(
        self,
        print_mock,
    ) -> None:
        secret_content = "private-document-content"
        model = FakeEmbeddingModel()
        document = Document(
            page_content=secret_content,
            metadata={
                "source": "D:/knowledge/private.txt",
                "page": 1,
                "chunk_index": 4,
            },
        )

        with self.assertRaises(EmbeddingInputTooLongError) as context:
            validate_embedding_inputs([document], model)

        message = str(context.exception)
        self.assertIn("D:/knowledge/private.txt", message)
        self.assertIn(f"actual_tokens={len(secret_content) + 2}", message)
        self.assertIn("max_tokens=5", message)
        self.assertIn("Reduce text_splitter chunk_size", message)
        self.assertNotIn(secret_content, message)
        model.embed_documents.assert_not_called()
        print_mock.assert_not_called()

    def test_empty_batch_is_valid_and_reports_model_limit(self) -> None:
        result = validate_embedding_inputs([], FakeEmbeddingModel())

        self.assertEqual(result.valid_documents, [])
        self.assertEqual(result.oversized_documents, [])
        self.assertEqual(result.max_token_length, 5)
        self.assertEqual(result.observed_max_token_length, 0)

    def test_fail_on_oversized_requires_boolean(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be a boolean"):
            validate_embedding_inputs(
                [],
                FakeEmbeddingModel(),
                fail_on_oversized="false",
            )


if __name__ == "__main__":
    unittest.main()
