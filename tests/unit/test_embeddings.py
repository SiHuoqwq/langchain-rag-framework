"""Network-free unit tests for Embedding configuration and factory behavior."""

import os
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from rag.config.settings import EmbeddingSettings
from rag.embeddings.factory import (
    create_embedding_model,
    inspect_embedding_input_lengths,
)


@patch.dict(os.environ, {}, clear=True)
class EmbeddingSettingsTests(unittest.TestCase):
    def test_defaults_select_local_cpu_bge_model(self) -> None:
        settings = EmbeddingSettings(_env_file=None)

        self.assertEqual(settings.embedding_provider, "huggingface")
        self.assertEqual(settings.embedding_model_name, "BAAI/bge-small-zh-v1.5")
        self.assertEqual(settings.embedding_device, "cpu")
        self.assertIs(settings.embedding_normalize, True)
        self.assertEqual(settings.embedding_batch_size, 16)

    def test_empty_cache_folder_uses_default_cache(self) -> None:
        settings = EmbeddingSettings(
            embedding_cache_folder="   ",
            _env_file=None,
        )

        self.assertIsNone(settings.embedding_cache_folder)

    def test_invalid_batch_size_fails_fast(self) -> None:
        for batch_size in (0, -1, 1.5, True, "invalid"):
            with self.subTest(batch_size=batch_size):
                with self.assertRaises(ValidationError):
                    EmbeddingSettings(
                        embedding_batch_size=batch_size,
                        _env_file=None,
                    )


@patch.dict(os.environ, {}, clear=True)
class EmbeddingFactoryTests(unittest.TestCase):
    @patch("rag.embeddings.factory.HuggingFaceEmbeddings")
    def test_factory_passes_model_device_normalization_and_batch_size(
        self,
        embeddings_class,
    ) -> None:
        settings = EmbeddingSettings(
            embedding_model_name="test/model",
            embedding_device="cuda",
            embedding_normalize=False,
            embedding_batch_size=8,
            _env_file=None,
        )

        model = create_embedding_model(settings)

        self.assertIs(model, embeddings_class.return_value)
        embeddings_class.assert_called_once_with(
            model_name="test/model",
            model_kwargs={"device": "cuda"},
            encode_kwargs={
                "normalize_embeddings": False,
                "batch_size": 8,
            },
        )

    @patch("rag.embeddings.factory.HuggingFaceEmbeddings")
    def test_nonempty_cache_folder_is_forwarded(self, embeddings_class) -> None:
        settings = EmbeddingSettings(
            embedding_cache_folder="D:/models/huggingface",
            _env_file=None,
        )

        create_embedding_model(settings)

        self.assertEqual(
            embeddings_class.call_args.kwargs["cache_folder"],
            "D:/models/huggingface",
        )

    @patch("rag.embeddings.factory.HuggingFaceEmbeddings")
    def test_empty_cache_folder_is_not_forwarded(self, embeddings_class) -> None:
        create_embedding_model(EmbeddingSettings(_env_file=None))

        self.assertNotIn("cache_folder", embeddings_class.call_args.kwargs)

    @patch("rag.embeddings.factory.HuggingFaceEmbeddings")
    def test_model_is_not_loaded_before_factory_call(self, embeddings_class) -> None:
        settings = EmbeddingSettings(_env_file=None)

        embeddings_class.assert_not_called()
        create_embedding_model(settings)
        embeddings_class.assert_called_once()

    def test_unsupported_provider_fails_clearly(self) -> None:
        settings = EmbeddingSettings(
            embedding_provider="remote-provider",
            _env_file=None,
        )

        with self.assertRaisesRegex(ValueError, "Unsupported embedding provider"):
            create_embedding_model(settings)

    @patch("builtins.print")
    @patch("rag.embeddings.factory.HuggingFaceEmbeddings")
    def test_factory_does_not_log_or_modify_input_texts(
        self,
        embeddings_class,
        print_mock,
    ) -> None:
        texts = ["文档一", "Document two"]
        original_texts = list(texts)
        model = create_embedding_model(EmbeddingSettings(_env_file=None))
        model.embed_documents.return_value = [[0.1], [0.2]]

        model.embed_documents(texts)

        self.assertEqual(texts, original_texts)
        print_mock.assert_not_called()


class EmbeddingInputDiagnosticsTests(unittest.TestCase):
    def test_reports_lengths_without_retaining_text(self) -> None:
        class FakeTokenizer:
            def __call__(self, text, **kwargs):
                del kwargs
                return {"input_ids": [101, *range(len(text)), 102]}

        class FakeClient:
            tokenizer = FakeTokenizer()
            max_seq_length = 5

        class FakeEmbeddingModel:
            client = FakeClient()

        texts = ["中文", "mixed文本"]
        original_texts = list(texts)

        reports = inspect_embedding_input_lengths(texts, FakeEmbeddingModel())

        self.assertEqual(texts, original_texts)
        self.assertEqual(reports[0].character_length, 2)
        self.assertEqual(reports[0].token_length, 4)
        self.assertFalse(reports[0].may_be_truncated)
        self.assertTrue(reports[1].may_be_truncated)
        self.assertFalse(hasattr(reports[0], "text"))


if __name__ == "__main__":
    unittest.main()
