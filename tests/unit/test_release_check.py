from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.release_check import (
    CheckResult,
    build_isolated_health_environment,
    check_isolated_health,
    check_docs_for_false_claims,
    check_env_example,
    check_local_secret_leaks,
    check_suspected_secret_patterns,
    check_tracked_files,
    check_tracked_secret_values,
    check_version_consistency,
    main,
)
from tests.support.secrets import high_risk_test_token


TEMP_PARENT = Path("D:/Codex/Temp")


def make_version_fixture(
    test_case: unittest.TestCase,
    *,
    version: str,
) -> Path:
    TEMP_PARENT.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.TemporaryDirectory(
        prefix="rag-release-check-unit-",
        dir=TEMP_PARENT,
    )
    test_case.addCleanup(temporary.cleanup)
    root = Path(temporary.name)
    paths = (
        root / "app/api",
        root / "frontend",
        root / "docs",
        root / "src/langchain_rag_framework.egg-info",
    )
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "fixture"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    (root / "app/api/main.py").write_text(
        f'app = FastAPI(version="{version}")\n',
        encoding="utf-8",
    )
    package = {"name": "fixture", "version": version}
    (root / "frontend/package.json").write_text(
        json.dumps(package),
        encoding="utf-8",
    )
    (root / "frontend/package-lock.json").write_text(
        json.dumps(
            {
                "name": "fixture",
                "version": version,
                "packages": {
                    "": {"name": "fixture", "version": version}
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        f"当前版本：`v{version}` Local Release Candidate\n",
        encoding="utf-8",
    )
    (root / "docs/manual-acceptance.md").write_text(
        f"# v{version} 本地发布候选验收\n",
        encoding="utf-8",
    )
    (
        root / "src/langchain_rag_framework.egg-info/PKG-INFO"
    ).write_text(
        f"Metadata-Version: 2.2\nVersion: {version}\n",
        encoding="utf-8",
    )
    return root


class ReleaseCheckTests(unittest.TestCase):
    def make_secret_root(self) -> Path:
        TEMP_PARENT.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(
            prefix="rag-secret-gate-unit-",
            dir=TEMP_PARENT,
        )
        self.addCleanup(temporary.cleanup)
        return Path(temporary.name)

    def test_local_environment_secret_in_tracked_file_fails(self) -> None:
        root = self.make_secret_root()
        secret = "runtime-" + "private-value"
        (root / "tracked.txt").write_text(secret, encoding="utf-8")

        result = check_local_secret_leaks(
            root,
            ["tracked.txt"],
            environment={"DEEPSEEK_API_KEY": secret},
        )

        self.assertFalse(result.passed)
        self.assertIn("tracked.txt:1", result.detail)
        self.assertNotIn(secret, result.detail)

    def test_local_environment_secret_in_tests_directory_fails(self) -> None:
        root = self.make_secret_root()
        secret = "runtime-" + "tests-private-value"
        path = root / "tests/test_fixture.py"
        path.parent.mkdir(parents=True)
        path.write_text(secret, encoding="utf-8")

        result = check_local_secret_leaks(
            root,
            ["tests/test_fixture.py"],
            environment={"PROVIDER_TOKEN": secret},
        )

        self.assertFalse(result.passed)
        self.assertIn("tests/test_fixture.py:1", result.detail)

    def test_local_environment_secret_in_docs_directory_fails(self) -> None:
        root = self.make_secret_root()
        secret = "runtime-" + "docs-private-value"
        path = root / "docs/example.md"
        path.parent.mkdir(parents=True)
        path.write_text(secret, encoding="utf-8")

        result = check_local_secret_leaks(
            root,
            ["docs/example.md"],
            environment={"AUTHORIZATION_SECRET": secret},
        )

        self.assertFalse(result.passed)
        self.assertIn("docs/example.md:1", result.detail)

    def test_local_dotenv_secret_in_tracked_file_fails(self) -> None:
        root = self.make_secret_root()
        secret = "runtime-" + "dotenv-private-value"
        (root / ".env").write_text(
            f"DEEPSEEK_API_KEY={secret}\n",
            encoding="utf-8",
        )
        (root / "tracked.txt").write_text(secret, encoding="utf-8")

        result = check_local_secret_leaks(
            root,
            ["tracked.txt"],
            environment={},
        )

        self.assertFalse(result.passed)
        self.assertIn("tracked.txt:1", result.detail)

    def test_local_secret_in_large_tracked_file_fails(self) -> None:
        root = self.make_secret_root()
        secret = "runtime-" + "large-file-private-value"
        path = root / "large.txt"
        path.write_text(
            ("x" * (1024 * 1024 + 1)) + "\n" + secret,
            encoding="utf-8",
        )

        result = check_local_secret_leaks(
            root,
            ["large.txt"],
            environment={"PROVIDER_TOKEN": secret},
        )

        self.assertFalse(result.passed)
        self.assertIn("large.txt:2", result.detail)

    def test_local_secret_in_binary_tracked_file_fails(self) -> None:
        root = self.make_secret_root()
        secret = "runtime-" + "binary-private-value"
        (root / "tracked.bin").write_bytes(
            b"\x00\x01" + secret.encode("ascii")
        )

        result = check_local_secret_leaks(
            root,
            ["tracked.bin"],
            environment={"PASSWORD": secret},
        )

        self.assertFalse(result.passed)
        self.assertIn("tracked.bin:1", result.detail)

    def test_empty_and_obvious_placeholder_values_do_not_fail(self) -> None:
        root = self.make_secret_root()
        (root / "tracked.txt").write_text(
            "test-only-api-key\nyour_api_key_here\n",
            encoding="utf-8",
        )

        result = check_local_secret_leaks(
            root,
            ["tracked.txt"],
            environment={
                "DEEPSEEK_API_KEY": "",
                "PROVIDER_TOKEN": "test-only-api-key",
                "PASSWORD": "your_api_key_here",
            },
        )

        self.assertTrue(result.passed, result.detail)

    def test_safe_placeholders_pass_suspected_pattern_scan(self) -> None:
        root = self.make_secret_root()
        (root / "tracked.txt").write_text(
            "test-only-api-key\ndummy-provider-key\nyour_api_key_here\n",
            encoding="utf-8",
        )

        result = check_suspected_secret_patterns(
            root,
            ["tracked.txt"],
        )

        self.assertTrue(result.passed, result.detail)

    def test_runtime_concatenation_source_passes_tracked_pattern_scan(
        self,
    ) -> None:
        root = self.make_secret_root()
        path = root / "tests/test_token_fixture.py"
        path.parent.mkdir(parents=True)
        path.write_text(
            'token = "".join(("s", "k", "-", "unit", "-", "x" * 24))\n',
            encoding="utf-8",
        )

        result = check_suspected_secret_patterns(
            root,
            ["tests/test_token_fixture.py"],
        )

        self.assertTrue(result.passed, result.detail)

    def test_complete_high_risk_token_format_fails_by_default(self) -> None:
        root = self.make_secret_root()
        secret = high_risk_test_token()
        (root / "tracked.txt").write_text(secret, encoding="utf-8")

        result = check_suspected_secret_patterns(
            root,
            ["tracked.txt"],
        )

        self.assertFalse(result.passed)
        self.assertIn("tracked.txt:1", result.detail)

    def test_high_risk_pattern_in_large_tracked_file_fails(self) -> None:
        root = self.make_secret_root()
        path = root / "large.txt"
        path.write_text(
            ("x" * (1024 * 1024 + 1))
            + "\n"
            + high_risk_test_token(),
            encoding="utf-8",
        )

        result = check_suspected_secret_patterns(
            root,
            ["large.txt"],
        )

        self.assertFalse(result.passed)
        self.assertIn("large.txt:2", result.detail)

    def test_unauthorized_fake_token_in_tests_directory_fails(self) -> None:
        root = self.make_secret_root()
        path = root / "tests/new_fixture.py"
        path.parent.mkdir(parents=True)
        path.write_text(
            f"# fake test value\nTOKEN={high_risk_test_token()}\n",
            encoding="utf-8",
        )

        result = check_suspected_secret_patterns(
            root,
            ["tests/new_fixture.py"],
        )

        self.assertFalse(result.passed)
        self.assertIn("tests/new_fixture.py:2", result.detail)

    def test_suspected_pattern_detail_contains_no_value_or_fragments(
        self,
    ) -> None:
        root = self.make_secret_root()
        secret = high_risk_test_token()
        (root / "tracked.txt").write_text(secret, encoding="utf-8")

        result = check_suspected_secret_patterns(
            root,
            ["tracked.txt"],
        )

        self.assertFalse(result.passed)
        self.assertNotIn(secret, result.detail)
        self.assertNotIn(secret[:8], result.detail)
        self.assertNotIn(secret[-8:], result.detail)

    def test_env_example_allows_safe_placeholder(self) -> None:
        root = self.make_secret_root()
        path = root / ".env.example"
        path.write_text(
            "DEEPSEEK_API_KEY=your_api_key_here\n",
            encoding="utf-8",
        )

        result = check_env_example(path)

        self.assertTrue(result.passed, result.detail)

    def test_secret_checks_skip_runtime_data_without_modifying_it(self) -> None:
        root = self.make_secret_root()
        secret = high_risk_test_token()
        chroma = root / "data/chroma/index.bin"
        upload = root / "data/uploads/private.txt"
        chroma.parent.mkdir(parents=True)
        upload.parent.mkdir(parents=True)
        chroma.write_bytes(secret.encode("ascii"))
        upload.write_text(secret, encoding="utf-8")
        before = (chroma.read_bytes(), upload.read_bytes())
        tracked = [
            "data/chroma/index.bin",
            "data/uploads/private.txt",
        ]

        pattern_result = check_suspected_secret_patterns(root, tracked)
        local_result = check_local_secret_leaks(
            root,
            tracked,
            environment={"DEEPSEEK_API_KEY": secret},
        )

        self.assertTrue(pattern_result.passed, pattern_result.detail)
        self.assertTrue(local_result.passed, local_result.detail)
        self.assertEqual(before, (chroma.read_bytes(), upload.read_bytes()))

    def test_isolated_health_environment_uses_temp_chroma_and_fake_key(
        self,
    ) -> None:
        root = self.make_secret_root()

        environment = build_isolated_health_environment(root)

        self.assertEqual(
            Path(environment["CHROMA_PERSIST_DIRECTORY"]),
            root / "chroma",
        )
        self.assertEqual(
            environment["DEEPSEEK_API_KEY"],
            "test-only-api-key",
        )
        self.assertNotIn(
            str(Path(__file__).resolve().parents[2] / "data"),
            "\n".join(environment.values()),
        )

    def test_isolated_health_check_propagates_environment_and_cleans_temp(
        self,
    ) -> None:
        project = self.make_secret_root()
        scripts = project / "scripts"
        scripts.mkdir()
        (scripts / "health_check.py").write_text(
            "\n".join(
                (
                    "import os",
                    "from pathlib import Path",
                    "root = Path(os.environ['RAG_RELEASE_CHECK_ROOT'])",
                    "chroma = Path(os.environ['CHROMA_PERSIST_DIRECTORY'])",
                    "assert chroma == root / 'chroma'",
                    "assert os.environ['DEEPSEEK_API_KEY'] == "
                    "'test-only-api-key'",
                )
            ),
            encoding="utf-8",
        )
        temp_parent = project / "temp"
        temp_parent.mkdir()

        result = check_isolated_health(
            project_root=project,
            temp_parent=temp_parent,
        )

        self.assertTrue(result.passed, result.detail)
        self.assertEqual(list(temp_parent.iterdir()), [])

    def test_tracked_env_and_runtime_data_are_detected(self) -> None:
        results = check_tracked_files(["README.md", ".env", "data/chroma/chroma.sqlite3", "data/uploads/a.txt"])
        self.assertFalse(results[0].passed)
        self.assertFalse(results[1].passed)

    def test_clean_tracked_file_set_passes(self) -> None:
        results = check_tracked_files(["README.md", ".env.example", "src/rag/config/settings.py"])
        self.assertTrue(all(result.passed for result in results))

    def test_env_example_failure_does_not_print_secret(self) -> None:
        secret = high_risk_test_token()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env.example"
            path.write_text(f"DEEPSEEK_API_KEY={secret}\n", encoding="utf-8")
            result = check_env_example(path)
        self.assertFalse(result.passed)
        self.assertNotIn(secret, result.detail)

    def test_version_consistency_accepts_matching_active_versions(self) -> None:
        root = make_version_fixture(self, version="0.1.0")

        result = check_version_consistency(root)

        self.assertTrue(result.passed, result.detail)

    def test_version_consistency_reports_path_not_file_content(self) -> None:
        root = make_version_fixture(self, version="0.1.0")
        (root / "app/api/main.py").write_text(
            'version="9.9.9"',
            encoding="utf-8",
        )

        result = check_version_consistency(root)

        self.assertFalse(result.passed)
        self.assertIn("app/api/main.py", result.detail)
        self.assertNotIn('version="9.9.9"', result.detail)

    def test_version_consistency_allows_ignored_pkg_info_to_be_absent(
        self,
    ) -> None:
        root = make_version_fixture(self, version="0.2.0")
        (
            root / "src/langchain_rag_framework.egg-info/PKG-INFO"
        ).unlink()

        result = check_version_consistency(root)

        self.assertTrue(result.passed, result.detail)

    def test_tracked_secret_scan_reports_location_without_value(self) -> None:
        secret = high_risk_test_token()
        TEMP_PARENT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="rag-secret-check-unit-",
            dir=TEMP_PARENT,
        ) as directory:
            root = Path(directory)
            (root / "tracked.txt").write_text(
                f"TOKEN={secret}\n",
                encoding="utf-8",
            )

            result = check_tracked_secret_values(root, ["tracked.txt"])

        self.assertFalse(result.passed)
        self.assertIn("tracked.txt:1", result.detail)
        self.assertNotIn(secret, result.detail)

    def test_tracked_secret_scan_detects_binary_files(self) -> None:
        TEMP_PARENT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="rag-secret-check-unit-",
            dir=TEMP_PARENT,
        ) as directory:
            root = Path(directory)
            (root / "tracked.bin").write_bytes(
                b"\x00" + high_risk_test_token().encode("ascii")
            )

            result = check_tracked_secret_values(root, ["tracked.bin"])

        self.assertFalse(result.passed)
        self.assertIn("tracked.bin:1", result.detail)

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
        secret = high_risk_test_token()
        fake_results = [CheckResult(".env.example safety", False, "a secret-like value was detected")]
        output = StringIO()
        with patch("scripts.release_check.run_release_checks", return_value=fake_results), redirect_stdout(output):
            exit_code = main()
        self.assertEqual(exit_code, 1)
        self.assertNotIn(secret, output.getvalue())


if __name__ == "__main__":
    unittest.main()
