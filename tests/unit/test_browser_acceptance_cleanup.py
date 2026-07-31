from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import run_fullstack_browser_acceptance as acceptance


TEMP_PARENT = Path("D:/Codex/Temp")


class BrowserAcceptanceCleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        TEMP_PARENT.mkdir(parents=True, exist_ok=True)
        self.temp_root = Path(
            tempfile.mkdtemp(
                prefix="rag-v0.2.0-browser-cleanup-unit-",
                dir=TEMP_PARENT,
            )
        ).resolve()

    def tearDown(self) -> None:
        if self.temp_root.exists():
            shutil.rmtree(self.temp_root)

    def _safe_remove(self, path: Path, **kwargs: object) -> None:
        function = getattr(acceptance, "safe_remove_path", None)
        self.assertTrue(
            callable(function),
            "browser acceptance must expose safe_remove_path",
        )
        function(
            path,
            acceptance_root=self.temp_root,
            retry_delay=0,
            **kwargs,
        )

    def _run_with_fake_processes(
        self,
        result: dict[str, object],
        *,
        browser_returncode: int = 0,
        failure_writer_error: BaseException | None = None,
    ) -> tuple[BaseException | None, Path]:
        created: list[Path] = []
        process_id = 9000

        class FakeProcess:
            def __init__(self, pid: int, returncode: int = 0) -> None:
                self.pid = pid
                self.returncode = returncode

            def poll(self) -> int:
                return self.returncode

            def terminate(self) -> None:
                self.returncode = 0

            def wait(self, timeout: float | None = None) -> int:
                del timeout
                return self.returncode

            def kill(self) -> None:
                self.returncode = 0

        browser_info: list[acceptance.ProcessInfo] = []

        def create_workspace(parent: Path) -> Path:
            workspace = Path(
                tempfile.mkdtemp(prefix="rag-v0.2.0-browser-fake-run-", dir=parent)
            ).resolve()
            created.append(workspace)
            return workspace

        def popen(command: list[str], **kwargs: object) -> FakeProcess:
            nonlocal process_id
            process_id += 1
            is_browser = command[:2] == ["node", "scripts/fullstack-browser-smoke.mjs"]
            returncode = browser_returncode if is_browser else 0
            process = FakeProcess(process_id, returncode)
            if is_browser:
                environment = kwargs["env"]
                assert isinstance(environment, dict)
                root = Path(environment["RAG_BROWSER_ACCEPTANCE_ROOT"])
                browser_info.append(
                    acceptance.ProcessInfo(
                        process_id=process.pid + 100,
                        parent_process_id=process.pid,
                        name="chrome.exe",
                        command_line=f'chrome.exe --user-data-dir="{root}\\browser"',
                    )
                )
                output = kwargs["stdout"]
                output.write(json.dumps(result) + "\n")
                output.flush()
                close_file = root / "browser/browser-close.json"
                close_file.parent.mkdir(parents=True, exist_ok=True)
                close_file.write_text('{"closed": true}', encoding="utf-8")
            return process

        failure_writer = (
            mock.Mock(side_effect=failure_writer_error)
            if failure_writer_error is not None
            else mock.Mock()
        )
        error: BaseException | None = None
        with (
            mock.patch.object(acceptance, "create_acceptance_workspace", side_effect=create_workspace),
            mock.patch.object(acceptance.subprocess, "Popen", side_effect=popen),
            mock.patch.object(acceptance, "_wait_for_url"),
            mock.patch.object(acceptance, "_snapshot_processes", side_effect=lambda: tuple(browser_info)),
            mock.patch.object(acceptance, "_wait_for_browser_exit", return_value=()),
            mock.patch.object(acceptance, "fingerprint_paths", return_value=()),
            mock.patch.object(acceptance, "_write_sanitized_failure", failure_writer),
        ):
            try:
                acceptance.run_acceptance(acceptance.DEFAULT_PROJECT_ROOT, TEMP_PARENT)
            except BaseException as caught:
                error = caught
        self.assertEqual(len(created), 1)
        return error, created[0]

    def test_removes_regular_log_file(self) -> None:
        log = self.temp_root / "logs" / "api.log"
        log.parent.mkdir()
        log.write_text("fake log", encoding="utf-8")

        self._safe_remove(log)

        self.assertFalse(log.exists())

    def test_removes_regular_directory(self) -> None:
        directory = self.temp_root / "logs"
        directory.mkdir()

        self._safe_remove(directory)

        self.assertFalse(directory.exists())

    def test_removes_directory_with_files_and_subdirectories(self) -> None:
        directory = self.temp_root / "logs"
        nested = directory / "nested"
        nested.mkdir(parents=True)
        (directory / "api.log").write_text("fake", encoding="utf-8")
        (nested / "vite.log").write_text("fake", encoding="utf-8")

        self._safe_remove(directory)

        self.assertFalse(directory.exists())

    def test_missing_path_is_already_clean(self) -> None:
        missing = self.temp_root / "logs" / "missing.log"

        self._safe_remove(missing)

        self.assertFalse(missing.exists())

    def test_cleanup_is_idempotent(self) -> None:
        log = self.temp_root / "logs" / "api.log"
        log.parent.mkdir()
        log.write_text("fake", encoding="utf-8")

        self._safe_remove(log)
        self._safe_remove(log)

        self.assertFalse(log.exists())

    def test_acceptance_root_cleanup_is_idempotent(self) -> None:
        root = self.temp_root

        try:
            self._safe_remove(root)
            self._safe_remove(root)
        except Exception as error:
            self.fail(f"root cleanup was not idempotent: {type(error).__name__}")

        self.assertFalse(root.exists())

    def test_closed_log_handle_can_be_removed(self) -> None:
        log = self.temp_root / "logs" / "api.log"
        log.parent.mkdir()
        handle = log.open("w", encoding="utf-8")
        handle.write("fake")
        handle.close()

        self._safe_remove(log)

        self.assertTrue(handle.closed)
        self.assertFalse(log.exists())

    def test_partial_log_open_failure_closes_prior_handles(self) -> None:
        opener = getattr(acceptance, "open_acceptance_log_handles", None)
        self.assertTrue(
            callable(opener),
            "browser acceptance must close partial log-open state",
        )
        first_handle = io.StringIO()
        log_paths = (
            self.temp_root / "api.log",
            self.temp_root / "vite.log",
            self.temp_root / "browser.log",
        )

        with mock.patch.object(
            Path,
            "open",
            side_effect=(first_handle, PermissionError("second open failed")),
        ):
            with self.assertRaises(PermissionError):
                opener(log_paths)

        self.assertTrue(first_handle.closed)

    def test_not_a_directory_error_is_retried_and_reclassified(self) -> None:
        log = self.temp_root / "logs" / "api.log"
        log.parent.mkdir()
        log.write_text("fake", encoding="utf-8")
        original_unlink = Path.unlink
        attempts = 0

        def flaky_unlink(path: Path, *args: object, **kwargs: object) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise NotADirectoryError("transient test failure")
            original_unlink(path, *args, **kwargs)

        with mock.patch.object(Path, "unlink", new=flaky_unlink):
            self._safe_remove(log)

        self.assertEqual(attempts, 2)
        self.assertFalse(log.exists())

    def test_permission_error_is_retried(self) -> None:
        log = self.temp_root / "logs" / "api.log"
        log.parent.mkdir()
        log.write_text("fake", encoding="utf-8")
        original_unlink = Path.unlink
        attempts = 0

        def flaky_unlink(path: Path, *args: object, **kwargs: object) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise PermissionError("transient test failure")
            original_unlink(path, *args, **kwargs)

        with mock.patch.object(Path, "unlink", new=flaky_unlink):
            self._safe_remove(log)

        self.assertEqual(attempts, 2)
        self.assertFalse(log.exists())

    def test_retry_reclassifies_directory_that_becomes_file(self) -> None:
        changing = self.temp_root / "changing"
        changing.mkdir()
        (changing / "old.log").write_text("fake", encoding="utf-8")
        original_rmtree = shutil.rmtree
        attempts = 0

        def replace_directory(path: Path, *args: object, **kwargs: object) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                original_rmtree(path)
                Path(path).write_text("replacement", encoding="utf-8")
                raise NotADirectoryError("path type changed")
            original_rmtree(path, *args, **kwargs)

        with mock.patch.object(shutil, "rmtree", new=replace_directory):
            self._safe_remove(changing)

        self.assertEqual(attempts, 1)
        self.assertFalse(changing.exists())

    def test_path_deleted_during_retry_is_success(self) -> None:
        log = self.temp_root / "logs" / "api.log"
        log.parent.mkdir()
        log.write_text("fake", encoding="utf-8")
        original_unlink = Path.unlink

        def delete_then_report_missing(
            path: Path,
            *args: object,
            **kwargs: object,
        ) -> None:
            original_unlink(path, *args, **kwargs)
            raise FileNotFoundError("removed concurrently")

        with mock.patch.object(Path, "unlink", new=delete_then_report_missing):
            self._safe_remove(log)

        self.assertFalse(log.exists())

    def test_exhausted_retries_raise_and_leave_failure_visible(self) -> None:
        log = self.temp_root / "logs" / "api.log"
        log.parent.mkdir()
        log.write_text("fake", encoding="utf-8")

        with mock.patch.object(
            Path,
            "unlink",
            side_effect=PermissionError("still busy"),
        ):
            with self.assertRaises(getattr(acceptance, "CleanupError", RuntimeError)):
                self._safe_remove(log, retries=3)

        self.assertTrue(log.exists())

    def test_cleanup_failure_makes_gate_return_nonzero(self) -> None:
        cleanup_error = getattr(acceptance, "CleanupError", RuntimeError)
        with mock.patch.object(
            acceptance,
            "run_acceptance",
            side_effect=cleanup_error("sanitized cleanup failure"),
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                exit_code = acceptance.main()

        self.assertNotEqual(exit_code, 0)

    def test_rejects_path_outside_acceptance_root(self) -> None:
        outside = TEMP_PARENT / "browser-cleanup-outside.txt"
        outside.write_text("keep", encoding="utf-8")
        self.addCleanup(lambda: outside.unlink(missing_ok=True))

        with self.assertRaises(getattr(acceptance, "CleanupBoundaryError", RuntimeError)):
            self._safe_remove(outside)

        self.assertTrue(outside.exists())

    def test_rejects_protected_and_parent_paths(self) -> None:
        protected_paths = (
            acceptance.DEFAULT_PROJECT_ROOT,
            acceptance.DEFAULT_PROJECT_ROOT / "data/chroma",
            acceptance.DEFAULT_PROJECT_ROOT / "data/uploads",
            TEMP_PARENT,
            Path.home(),
            Path(TEMP_PARENT.anchor),
            self.temp_root / ".." / "escaped.txt",
        )

        for protected in protected_paths:
            with self.subTest(path=protected):
                with self.assertRaises(
                    getattr(acceptance, "CleanupBoundaryError", RuntimeError)
                ):
                    self._safe_remove(protected)

    @unittest.skipUnless(os.name == "nt", "Junction behavior is Windows-only")
    def test_rejects_child_path_that_traverses_junction_outside_root(self) -> None:
        outside = Path(
            tempfile.mkdtemp(prefix="browser-cleanup-outside-", dir=TEMP_PARENT)
        )
        outside_file = outside / "preserved.txt"
        outside_file.write_text("keep", encoding="utf-8")
        junction = self.temp_root / "outside-junction"
        completed = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(junction), str(outside)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0)
        try:
            with self.assertRaises(
                getattr(acceptance, "CleanupBoundaryError", RuntimeError)
            ):
                self._safe_remove(junction / "preserved.txt")
            self.assertEqual(outside_file.read_text(encoding="utf-8"), "keep")
            self._safe_remove(junction)
        finally:
            if os.path.lexists(junction):
                junction.rmdir()
            shutil.rmtree(outside)

    @unittest.skipUnless(os.name == "nt", "Junction behavior is Windows-only")
    def test_junction_is_removed_without_recursing_into_target(self) -> None:
        target = self.temp_root / "target"
        target.mkdir()
        preserved = target / "preserved.txt"
        preserved.write_text("keep", encoding="utf-8")
        junction = self.temp_root / "junction"
        completed = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(junction), str(target)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0)

        self._safe_remove(junction)

        self.assertFalse(os.path.lexists(junction))
        self.assertEqual(preserved.read_text(encoding="utf-8"), "keep")

    def test_cleanup_error_is_sanitized(self) -> None:
        secret_value = "sensitive-log-content-never-print"
        log = self.temp_root / "logs" / "api.log"
        log.parent.mkdir()
        log.write_text(secret_value, encoding="utf-8")

        with mock.patch.object(
            Path,
            "unlink",
            side_effect=PermissionError(secret_value),
        ):
            with self.assertRaises(Exception) as raised:
                self._safe_remove(log, retries=1)

        message = str(raised.exception)
        self.assertNotIn(secret_value, message)
        self.assertNotIn(str(self.temp_root), message)
        self.assertIn("logs/api.log", message.replace("\\", "/"))
        self.assertIn("PermissionError", message)

    def test_business_success_is_not_returned_when_workspace_cleanup_fails(self) -> None:
        finalize = getattr(acceptance, "finalize_acceptance", None)
        self.assertTrue(
            callable(finalize),
            "browser acceptance must finalize cleanup before returning success",
        )
        summary = acceptance.AcceptanceSummary(
            status="passed",
            api_port=1,
            frontend_port=2,
            uploaded_document_count=1,
            chat_requests=2,
            restored_answers=2,
            final_document_count=0,
            runtime_data_unchanged=True,
            stopped_process_ids=(),
            browser_process_ids=(),
            browser_close_confirmed=True,
        )
        cleanup_error = getattr(acceptance, "CleanupError", RuntimeError)

        with mock.patch.object(
            acceptance,
            "cleanup_acceptance_workspace",
            side_effect=cleanup_error("sanitized cleanup failure"),
            create=True,
        ):
            with self.assertRaises(cleanup_error):
                finalize(summary, self.temp_root)

    def test_malformed_success_result_cannot_bypass_workspace_cleanup(self) -> None:
        error, workspace = self._run_with_fake_processes(
            {"uploadedDocumentCount": 1}
        )
        try:
            self.assertIsNotNone(error)
            self.assertFalse(
                workspace.exists(),
                "malformed result bypassed workspace cleanup",
            )
        finally:
            if workspace.exists():
                shutil.rmtree(workspace)

    def test_failure_evidence_write_error_cannot_bypass_workspace_cleanup(self) -> None:
        error, workspace = self._run_with_fake_processes(
            {},
            browser_returncode=1,
            failure_writer_error=PermissionError("evidence unavailable"),
        )
        try:
            self.assertIsNotNone(error)
            self.assertFalse(
                workspace.exists(),
                "failure evidence error bypassed workspace cleanup",
            )
        finally:
            if workspace.exists():
                shutil.rmtree(workspace)

    def test_dist_failure_does_not_skip_acceptance_root_cleanup(self) -> None:
        workspace = self.temp_root
        calls: list[Path] = []

        def remove(path: Path, **kwargs: object) -> None:
            calls.append(Path(path))
            if kwargs.get("approved_exact_path") is not None:
                raise PermissionError("raw filesystem failure")
            shutil.rmtree(path)

        with mock.patch.object(acceptance, "safe_remove_path", side_effect=remove):
            try:
                acceptance.cleanup_acceptance_workspace(workspace)
            except Exception as error:
                self.assertIsInstance(error, acceptance.CleanupError)
            else:
                self.fail("raw filesystem cleanup failure was not propagated")

        self.assertEqual(len(calls), 2)
        self.assertFalse(workspace.exists())

    def test_workspace_creation_does_not_use_temporarydirectory_finalizer(self) -> None:
        create_workspace = getattr(acceptance, "create_acceptance_workspace", None)
        self.assertTrue(
            callable(create_workspace),
            "browser acceptance must create an explicit mkdtemp workspace",
        )
        with mock.patch.object(
            tempfile,
            "TemporaryDirectory",
            side_effect=AssertionError("implicit finalizer must not be used"),
        ):
            workspace = create_workspace(TEMP_PARENT)
        try:
            self.assertTrue(workspace.is_dir())
        finally:
            if workspace.exists():
                shutil.rmtree(workspace)

    def test_log_handle_verifier_rejects_an_open_parent_handle(self) -> None:
        verifier = getattr(acceptance, "assert_log_handles_closed", None)
        self.assertTrue(
            callable(verifier),
            "browser acceptance must verify parent log handles are closed",
        )
        log = self.temp_root / "api.log"
        handle = log.open("w", encoding="utf-8")
        try:
            with self.assertRaises(acceptance.AcceptanceError):
                verifier([handle])
        finally:
            handle.close()

    def test_log_handle_verifier_accepts_closed_parent_handles(self) -> None:
        verifier = getattr(acceptance, "assert_log_handles_closed", None)
        self.assertTrue(
            callable(verifier),
            "browser acceptance must verify parent log handles are closed",
        )
        log = self.temp_root / "api.log"
        handle = log.open("w", encoding="utf-8")
        handle.close()

        verifier([handle])


if __name__ == "__main__":
    unittest.main()
