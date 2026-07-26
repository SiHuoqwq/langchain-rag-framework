"""Tests for explicit FastAPI CORS configuration."""

import os
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from rag.config.settings import ApiSettings, RagSettings


@patch.dict(os.environ, {}, clear=True)
class ApiSettingsTests(unittest.TestCase):
    def test_local_vite_origin_is_default(self) -> None:
        settings = ApiSettings(_env_file=None)

        self.assertEqual(
            settings.cors_origins,
            ("http://localhost:5173",),
        )
        self.assertTrue(settings.api_cors_allow_credentials)

    def test_comma_separated_environment_origins_are_normalized(self) -> None:
        with patch.dict(
            os.environ,
            {
                "API_CORS_ORIGINS": (
                    "http://localhost:5173, https://workbench.example"
                ),
                "API_CORS_ALLOW_CREDENTIALS": "false",
            },
            clear=True,
        ):
            settings = ApiSettings(_env_file=None)

        self.assertEqual(
            settings.cors_origins,
            (
                "http://localhost:5173",
                "https://workbench.example",
            ),
        )
        self.assertFalse(settings.api_cors_allow_credentials)

    def test_wildcard_with_credentials_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            ApiSettings(
                API_CORS_ORIGINS="*",
                API_CORS_ALLOW_CREDENTIALS=True,
                _env_file=None,
            )

    def test_chat_history_defaults_are_bounded_and_enabled(self) -> None:
        settings = RagSettings(_env_file=None)

        self.assertEqual(settings.chat_history_max_messages, 6)
        self.assertEqual(settings.chat_history_max_chars, 6000)
        self.assertTrue(settings.chat_history_contextualization_enabled)

    def test_chat_history_environment_overrides_are_validated(self) -> None:
        with patch.dict(
            os.environ,
            {
                "CHAT_HISTORY_MAX_MESSAGES": "4",
                "CHAT_HISTORY_MAX_CHARS": "3200",
                "CHAT_HISTORY_CONTEXTUALIZATION_ENABLED": "false",
            },
            clear=True,
        ):
            settings = RagSettings(_env_file=None)

        self.assertEqual(settings.chat_history_max_messages, 4)
        self.assertEqual(settings.chat_history_max_chars, 3200)
        self.assertFalse(settings.chat_history_contextualization_enabled)

    def test_chat_history_message_limit_cannot_exceed_six(self) -> None:
        with self.assertRaises(ValidationError):
            RagSettings(
                CHAT_HISTORY_MAX_MESSAGES=7,
                _env_file=None,
            )


if __name__ == "__main__":
    unittest.main()
