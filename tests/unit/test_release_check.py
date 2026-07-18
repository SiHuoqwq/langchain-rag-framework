from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.release_check import (
    CheckResult,
    check_docs_for_false_claims,
    check_env_example,
    check_tracked_files,
    main,
)


class ReleaseCheckTests(unittest.TestCase):
    def test_tracked_env_and_runtime_data_are_detected(self) -> None:
        results = check_tracked_files(["README.md", ".env", "data/chroma/chroma.sqlite3", "data/uploads/a.txt"])
        self.assertFalse(results[0].passed)
        self.assertFalse(results[1].passed)

    def test_clean_tracked_file_set_passes(self) -> None:
        results = check_tracked_files(["README.md", ".env.example", "src/rag/config/settings.py"])
        self.assertTrue(all(result.passed for result in results))

    def test_env_example_failure_does_not_print_secret(self) -> None:
        secret = "sk-1234567890abcdef1234567890abcdef"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env.example"
            path.write_text(f"DEEPSEEK_API_KEY={secret}\n", encoding="utf-8")
            result = check_env_example(path)
        self.assertFalse(result.passed)
        self.assertNotIn(secret, result.detail)

    def test_documentation_does_not_claim_unimplemented_features(self) -> None:
        project_root = Path(__file__).resolve().parents[2]
        result = check_docs_for_false_claims(project_root)
        self.assertTrue(result.passed, result.detail)

    def test_changelog_keeps_unimplemented_features_out_of_implemented_section(self) -> None:
        project_root = Path(__file__).resolve().parents[2]
        text = (project_root / "CHANGELOG.md").read_text(encoding="utf-8")
        implemented = text.split("### 尚未实现", 1)[0]
        for capability in ("OCR", "Reranker", "Hybrid Search", "Agent", "Conversation Memory", "多租户"):
            self.assertNotIn(capability, implemented)
        self.assertIn("### 尚未实现", text)

    def test_release_main_does_not_echo_sensitive_command_output(self) -> None:
        secret = "sk-1234567890abcdef1234567890abcdef"
        fake_results = [CheckResult(".env.example safety", False, "a secret-like value was detected")]
        output = StringIO()
        with patch("scripts.release_check.run_release_checks", return_value=fake_results), redirect_stdout(output):
            exit_code = main()
        self.assertEqual(exit_code, 1)
        self.assertNotIn(secret, output.getvalue())


if __name__ == "__main__":
    unittest.main()
