from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.run_fullstack_browser_acceptance import (
    ProcessInfo,
    RuntimeDataChangedError,
    assert_fingerprints_equal,
    build_acceptance_environment,
    fingerprint_paths,
    owned_browser_processes,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMP_PARENT = Path("D:/Codex/Temp")


class FullstackBrowserAcceptanceTests(unittest.TestCase):
    def setUp(self) -> None:
        TEMP_PARENT.mkdir(parents=True, exist_ok=True)
        self._temporary_directory = tempfile.TemporaryDirectory(
            prefix="rag-browser-acceptance-unit-",
            dir=TEMP_PARENT,
        )
        self.temp_root = Path(self._temporary_directory.name).resolve()
        self.runtime_root = self.temp_root / "runtime"
        self.runtime_root.mkdir()
        (self.runtime_root / "existing.txt").write_text(
            "unchanged",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    def test_fingerprint_detects_added_files(self) -> None:
        before = fingerprint_paths([self.runtime_root])
        (self.runtime_root / "added.txt").write_text("new", encoding="utf-8")

        with self.assertRaises(RuntimeDataChangedError):
            assert_fingerprints_equal(
                before,
                fingerprint_paths([self.runtime_root]),
            )

    def test_fingerprint_detects_changed_files(self) -> None:
        before = fingerprint_paths([self.runtime_root])
        (self.runtime_root / "existing.txt").write_text(
            "changed",
            encoding="utf-8",
        )

        with self.assertRaises(RuntimeDataChangedError):
            assert_fingerprints_equal(
                before,
                fingerprint_paths([self.runtime_root]),
            )

    def test_fingerprint_detects_removed_files(self) -> None:
        before = fingerprint_paths([self.runtime_root])
        (self.runtime_root / "existing.txt").unlink()

        with self.assertRaises(RuntimeDataChangedError):
            assert_fingerprints_equal(
                before,
                fingerprint_paths([self.runtime_root]),
            )

    def test_fingerprint_is_stable_for_unchanged_files(self) -> None:
        before = fingerprint_paths([self.runtime_root])
        after = fingerprint_paths([self.runtime_root])

        assert_fingerprints_equal(before, after)

    def test_acceptance_environment_uses_only_temp_paths(self) -> None:
        env = build_acceptance_environment(
            temp_root=self.temp_root,
            api_port=18111,
            frontend_port=15111,
        )

        self.assertEqual(
            Path(env["CHROMA_PERSIST_DIRECTORY"]),
            self.temp_root / "chroma",
        )
        self.assertEqual(
            Path(env["RAG_BROWSER_ACCEPTANCE_ROOT"]),
            self.temp_root,
        )
        self.assertEqual(
            env["VITE_API_BASE_URL"],
            "http://127.0.0.1:18111",
        )
        self.assertEqual(env["DEEPSEEK_API_KEY"], "fake-browser-only")
        self.assertNotIn(
            str(PROJECT_ROOT / "data"),
            "\n".join(env.values()),
        )

    def test_owned_browser_processes_require_unique_acceptance_root(self) -> None:
        marker = str(self.temp_root)
        processes = (
            ProcessInfo(
                process_id=101,
                parent_process_id=50,
                name="chrome.exe",
                command_line=f'chrome.exe --user-data-dir="{marker}\\browser"',
            ),
            ProcessInfo(
                process_id=102,
                parent_process_id=50,
                name="chrome.exe",
                command_line='chrome.exe --user-data-dir="C:\\Users\\user"',
            ),
            ProcessInfo(
                process_id=103,
                parent_process_id=50,
                name="node.exe",
                command_line=f'node.exe "{marker}\\runner.mjs"',
            ),
        )

        owned = owned_browser_processes(
            processes,
            acceptance_root=self.temp_root,
        )

        self.assertEqual(tuple(process.process_id for process in owned), (101,))

    def test_owned_browser_processes_reject_ambiguous_browser_process(self) -> None:
        processes = (
            ProcessInfo(
                process_id=201,
                parent_process_id=50,
                name="msedge.exe",
                command_line=None,
            ),
        )

        owned = owned_browser_processes(
            processes,
            acceptance_root=self.temp_root,
        )

        self.assertEqual(owned, ())


if __name__ == "__main__":
    unittest.main()
