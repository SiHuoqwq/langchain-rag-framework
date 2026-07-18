"""Unit tests for DeepSeek settings and model construction."""

import os
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from rag.config.settings import Settings
from rag.llms.deepseek import create_deepseek_llm


class SettingsTests(unittest.TestCase):
    """Verify environment-variable parsing without reading real credentials."""

    @patch.dict(
        os.environ,
        {
            "DEEPSEEK_API_KEY": "unit-test-key",
            "DEEPSEEK_BASE_URL": "https://example.deepseek.test",
            "DEEPSEEK_MODEL": "test-model",
        },
        clear=True,
    )
    def test_settings_are_loaded_from_environment(self) -> None:
        settings = Settings()

        self.assertEqual(
            settings.deepseek_api_key.get_secret_value(),
            "unit-test-key",
        )
        self.assertEqual(
            settings.deepseek_base_url,
            "https://example.deepseek.test",
        )
        self.assertEqual(settings.deepseek_model, "test-model")
        self.assertNotIn("unit-test-key", repr(settings))

    @patch.dict(os.environ, {}, clear=True)
    def test_api_key_is_required(self) -> None:
        with self.assertRaises(ValidationError):
            Settings()


class DeepSeekFactoryTests(unittest.TestCase):
    """Verify ChatOpenAI construction without sending a network request."""

    @patch.dict(
        os.environ,
        {
            "DEEPSEEK_API_KEY": "unit-test-key",
            "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
            "DEEPSEEK_MODEL": "deepseek-v4-pro",
        },
        clear=True,
    )
    @patch("rag.llms.deepseek.ChatOpenAI")
    def test_factory_builds_chat_openai(self, chat_openai_mock) -> None:
        expected_model = chat_openai_mock.return_value

        model = create_deepseek_llm(settings=Settings())

        self.assertIs(model, expected_model)
        chat_openai_mock.assert_called_once()
        call_arguments = chat_openai_mock.call_args.kwargs
        self.assertEqual(call_arguments["model"], "deepseek-v4-pro")
        self.assertEqual(call_arguments["base_url"], "https://api.deepseek.com")
        self.assertEqual(call_arguments["temperature"], 0.0)
        self.assertEqual(
            call_arguments["api_key"].get_secret_value(),
            "unit-test-key",
        )


if __name__ == "__main__":
    unittest.main()
