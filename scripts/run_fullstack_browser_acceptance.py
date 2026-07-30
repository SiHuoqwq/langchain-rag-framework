"""Run the deterministic browser acceptance in an isolated local environment."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMP_PARENT = Path("D:/Codex/Temp")
FAILURE_OUTPUT = Path(
    "D:/Codex/Outputs/langchain-rag-v0.2.0-acceptance"
)
_BROWSER_NAMES = {
    "chrome",
    "chrome.exe",
    "chromium",
    "chromium.exe",
    "msedge",
    "msedge.exe",
}


class AcceptanceError(RuntimeError):
    """Raised when isolated browser acceptance cannot be proven safe."""


class RuntimeDataChangedError(AcceptanceError):
    """Raised when normal runtime data differs after acceptance."""


@dataclass(frozen=True)
class FileFingerprint:
    relative_path: str
    size: int
    mtime_ns: int
    sha256: str


@dataclass(frozen=True)
class ProcessInfo:
    process_id: int
    parent_process_id: int
    name: str
    command_line: str | None
    creation_date: str | None = None


@dataclass(frozen=True)
class AcceptanceSummary:
    status: str
    api_port: int
    frontend_port: int
    uploaded_document_count: int
    chat_requests: int
    restored_answers: int
    final_document_count: int
    runtime_data_unchanged: bool
    stopped_process_ids: tuple[int, ...]
    browser_process_ids: tuple[int, ...]
    browser_close_confirmed: bool


def fingerprint_paths(
    roots: Sequence[Path],
) -> tuple[FileFingerprint, ...]:
    fingerprints: list[FileFingerprint] = []
    for root_index, raw_root in enumerate(roots):
        root = raw_root.resolve()
        if not root.exists():
            continue
        files = (path for path in root.rglob("*") if path.is_file())
        for path in files:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            stat = path.stat()
            relative = path.relative_to(root).as_posix()
            fingerprints.append(
                FileFingerprint(
                    relative_path=f"{root_index}:{relative}",
                    size=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                    sha256=digest.hexdigest(),
                )
            )
    return tuple(sorted(fingerprints, key=lambda item: item.relative_path))


def assert_fingerprints_equal(
    before: tuple[FileFingerprint, ...],
    after: tuple[FileFingerprint, ...],
) -> None:
    if before != after:
        raise RuntimeDataChangedError(
            "Normal data/chroma or data/uploads fingerprint changed."
        )


def build_acceptance_environment(
    *,
    temp_root: Path,
    api_port: int,
    frontend_port: int,
) -> dict[str, str]:
    root = temp_root.resolve()
    paths = {
        "CHROMA_PERSIST_DIRECTORY": root / "chroma",
        "RAG_BROWSER_ACCEPTANCE_ROOT": root,
        "RAG_BROWSER_OUTPUT_DIRECTORY": root / "browser",
        "HF_HOME": root / "cache" / "huggingface",
        "HUGGINGFACE_HUB_CACHE": root / "cache" / "huggingface" / "hub",
        "TRANSFORMERS_CACHE": root / "cache" / "huggingface" / "transformers",
        "SENTENCE_TRANSFORMERS_HOME": (
            root / "cache" / "sentence-transformers"
        ),
        "TMP": root / "temp",
        "TEMP": root / "temp",
        "TMPDIR": root / "temp",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return {
        **{name: str(path) for name, path in paths.items()},
        "DEEPSEEK_API_KEY": "fake-browser-only",
        "DEEPSEEK_MODEL": "fake-browser-llm",
        "RAG_BROWSER_API_BASE": f"http://127.0.0.1:{api_port}",
        "RAG_BROWSER_FRONTEND_URL": f"http://127.0.0.1:{frontend_port}",
        "VITE_API_BASE_URL": f"http://127.0.0.1:{api_port}",
        "PYTHONUTF8": "1",
    }


def owned_browser_processes(
    processes: Iterable[ProcessInfo],
    *,
    acceptance_root: Path,
) -> tuple[ProcessInfo, ...]:
    marker = os.path.normcase(str(acceptance_root.resolve()))
    owned = [
        process
        for process in processes
        if process.name.lower() in _BROWSER_NAMES
        and process.command_line
        and marker
        in os.path.normcase(process.command_line.replace("/", os.sep))
    ]
    return tuple(sorted(owned, key=lambda process: process.process_id))


def _browser_process_family(
    processes: Sequence[ProcessInfo],
    acceptance_root: Path,
) -> tuple[ProcessInfo, ...]:
    owned_by_pid = {
        process.process_id: process
        for process in owned_browser_processes(
            processes,
            acceptance_root=acceptance_root,
        )
    }
    changed = True
    while changed:
        changed = False
        for process in processes:
            if (
                process.name.lower() in _BROWSER_NAMES
                and process.parent_process_id in owned_by_pid
                and process.process_id not in owned_by_pid
            ):
                owned_by_pid[process.process_id] = process
                changed = True
    return tuple(
        sorted(owned_by_pid.values(), key=lambda process: process.process_id)
    )


def _snapshot_processes() -> tuple[ProcessInfo, ...]:
    command = (
        "Get-CimInstance Win32_Process | "
        "Select-Object ProcessId,ParentProcessId,Name,CommandLine,CreationDate "
        "| ConvertTo-Json -Compress"
    )
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", command],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    if completed.returncode != 0:
        raise AcceptanceError("Unable to inspect process ownership safely.")
    payload = completed.stdout.strip()
    if not payload:
        return ()
    raw_items = json.loads(payload)
    if isinstance(raw_items, dict):
        raw_items = [raw_items]
    return tuple(
        ProcessInfo(
            process_id=int(item["ProcessId"]),
            parent_process_id=int(item["ParentProcessId"]),
            name=str(item.get("Name") or ""),
            command_line=item.get("CommandLine"),
            creation_date=(
                str(item["CreationDate"]) if item.get("CreationDate") else None
            ),
        )
        for item in raw_items
    )


def _allocate_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _wait_for_url(url: str, process: subprocess.Popen[str]) -> None:
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise AcceptanceError(
                f"Acceptance service exited before readiness: {url}"
            )
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if 200 <= response.status < 400:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(0.25)
    raise AcceptanceError(f"Timed out waiting for acceptance service: {url}")


def _stop_captured_process(
    process: subprocess.Popen[str],
    stopped_process_ids: list[int],
) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
    if process.poll() is None:
        raise AcceptanceError(
            f"Captured process {process.pid} did not exit safely."
        )
    stopped_process_ids.append(process.pid)


def _matching_process_still_exists(
    expected: ProcessInfo,
    current: Sequence[ProcessInfo],
) -> bool:
    for process in current:
        if process.process_id != expected.process_id:
            continue
        if (
            expected.creation_date
            and process.creation_date
            and process.creation_date != expected.creation_date
        ):
            return False
        return True
    return False


def _wait_for_browser_exit(
    observed: dict[int, ProcessInfo],
) -> tuple[ProcessInfo, ...]:
    deadline = time.monotonic() + 15
    remaining: tuple[ProcessInfo, ...] = tuple(observed.values())
    while remaining and time.monotonic() < deadline:
        snapshot = _snapshot_processes()
        remaining = tuple(
            process
            for process in observed.values()
            if _matching_process_still_exists(process, snapshot)
        )
        if remaining:
            time.sleep(0.25)
    return remaining


def _terminate_attributable_browser_processes(
    remaining: Sequence[ProcessInfo],
) -> None:
    for process in remaining:
        current = _snapshot_processes()
        if not _matching_process_still_exists(process, current):
            continue
        completed = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                "Stop-Process -Id $args[0] -Force",
                str(process.process_id),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if completed.returncode != 0:
            raise AcceptanceError(
                "Unable to stop an attributable browser process safely: "
                f"{process.process_id}"
            )
    still_running = _wait_for_browser_exit(
        {process.process_id: process for process in remaining}
    )
    if still_running:
        raise AcceptanceError(
            "Attributable browser cleanup could not be confirmed: "
            + ",".join(
                str(process.process_id) for process in still_running
            )
        )


def _write_sanitized_failure(
    *,
    error: BaseException,
    logs: Sequence[Path],
) -> None:
    FAILURE_OUTPUT.mkdir(parents=True, exist_ok=True)
    evidence = {
        "status": "failed",
        "error_type": type(error).__name__,
        "error": str(error),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (FAILURE_OUTPUT / "failure.json").write_text(
        json.dumps(evidence, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )
    for log in logs:
        if log.is_file():
            shutil.copyfile(log, FAILURE_OUTPUT / log.name)


def run_acceptance(
    project_root: Path,
    temp_parent: Path,
) -> AcceptanceSummary:
    project = project_root.resolve()
    temp_parent = temp_parent.resolve()
    temp_parent.mkdir(parents=True, exist_ok=True)
    runtime_roots = (project / "data/chroma", project / "data/uploads")
    runtime_before = fingerprint_paths(runtime_roots)
    api_port = _allocate_port()
    frontend_port = _allocate_port()
    while frontend_port == api_port:
        frontend_port = _allocate_port()

    processes: list[subprocess.Popen[str]] = []
    stopped_process_ids: list[int] = []
    observed_browser: dict[int, ProcessInfo] = {}
    logs: list[Path] = []
    temporary = tempfile.TemporaryDirectory(
        prefix="rag-v0.2.0-browser-",
        dir=temp_parent,
    )
    temp_root = Path(temporary.name).resolve()
    acceptance_error: BaseException | None = None

    try:
        for name in ("chroma", "uploads", "fixtures", "logs", "browser", "cache"):
            (temp_root / name).mkdir(parents=True, exist_ok=True)
        overrides = build_acceptance_environment(
            temp_root=temp_root,
            api_port=api_port,
            frontend_port=frontend_port,
        )
        environment = os.environ.copy()
        environment.update(overrides)
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(project / "src"), str(project)]
        )

        api_log = temp_root / "logs/api.log"
        vite_log = temp_root / "logs/vite.log"
        browser_log = temp_root / "logs/browser.log"
        logs.extend((api_log, vite_log, browser_log))
        api_handle = api_log.open("w", encoding="utf-8")
        vite_handle = vite_log.open("w", encoding="utf-8")
        browser_handle = browser_log.open("w+", encoding="utf-8")
        try:
            api_process = subprocess.Popen(
                [
                    str(project / ".venv/Scripts/python.exe"),
                    "-m",
                    "uvicorn",
                    "tests.e2e.fake_fullstack_api:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(api_port),
                ],
                cwd=project,
                env=environment,
                stdout=api_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            processes.append(api_process)
            vite_process = subprocess.Popen(
                [
                    "node",
                    "node_modules/vite/bin/vite.js",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(frontend_port),
                    "--strictPort",
                ],
                cwd=project / "frontend",
                env=environment,
                stdout=vite_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            processes.append(vite_process)
            _wait_for_url(
                f"http://127.0.0.1:{api_port}/api/documents",
                api_process,
            )
            _wait_for_url(
                f"http://127.0.0.1:{frontend_port}/",
                vite_process,
            )

            browser_process = subprocess.Popen(
                ["node", "scripts/fullstack-browser-smoke.mjs"],
                cwd=project / "frontend",
                env=environment,
                stdout=browser_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            processes.append(browser_process)
            deadline = time.monotonic() + 120
            while browser_process.poll() is None:
                family = _browser_process_family(
                    _snapshot_processes(),
                    temp_root,
                )
                observed_browser.update(
                    {process.process_id: process for process in family}
                )
                if time.monotonic() >= deadline:
                    raise AcceptanceError("Browser acceptance timed out.")
                time.sleep(0.2)
            family = _browser_process_family(_snapshot_processes(), temp_root)
            observed_browser.update(
                {process.process_id: process for process in family}
            )
            if browser_process.returncode != 0:
                raise AcceptanceError(
                    "Browser acceptance runner exited nonzero."
                )
            if not observed_browser:
                raise AcceptanceError(
                    "No browser process could be attributed to this acceptance run."
                )

            close_sentinel = temp_root / "browser/browser-close.json"
            if not close_sentinel.is_file():
                raise AcceptanceError(
                    "browser.close() completion was not confirmed."
                )
            close_state = json.loads(
                close_sentinel.read_text(encoding="utf-8")
            )
            if close_state != {"closed": True}:
                raise AcceptanceError(
                    "browser.close() completion sentinel was invalid."
                )
            remaining = _wait_for_browser_exit(observed_browser)
            if remaining:
                raise AcceptanceError(
                    "Browser child processes remained after browser.close(): "
                    + ",".join(str(process.process_id) for process in remaining)
                )

            browser_handle.flush()
            browser_handle.seek(0)
            result_lines = [
                line.strip()
                for line in browser_handle.readlines()
                if line.strip().startswith("{")
            ]
            if not result_lines:
                raise AcceptanceError(
                    "Browser acceptance did not emit a JSON result."
                )
            result = json.loads(result_lines[-1])
        finally:
            api_handle.close()
            vite_handle.close()
            browser_handle.close()

        for process in reversed(processes):
            _stop_captured_process(process, stopped_process_ids)
        processes.clear()
        assert_fingerprints_equal(
            runtime_before,
            fingerprint_paths(runtime_roots),
        )
        summary = AcceptanceSummary(
            status="passed",
            api_port=api_port,
            frontend_port=frontend_port,
            uploaded_document_count=int(result["uploadedDocumentCount"]),
            chat_requests=int(result["chatRequests"]),
            restored_answers=int(result["restoredAnswers"]),
            final_document_count=int(result["finalDocumentCount"]),
            runtime_data_unchanged=True,
            stopped_process_ids=tuple(sorted(stopped_process_ids)),
            browser_process_ids=tuple(sorted(observed_browser)),
            browser_close_confirmed=True,
        )
        temporary.cleanup()
        return summary
    except BaseException as error:
        acceptance_error = error
        cleanup_errors: list[str] = []
        try:
            family = _browser_process_family(
                _snapshot_processes(),
                temp_root,
            )
            observed_browser.update(
                {process.process_id: process for process in family}
            )
        except BaseException as cleanup_error:
            cleanup_errors.append(str(cleanup_error))
        for process in reversed(processes):
            try:
                _stop_captured_process(process, stopped_process_ids)
            except BaseException as cleanup_error:
                cleanup_errors.append(str(cleanup_error))
        try:
            remaining = _wait_for_browser_exit(observed_browser)
            if remaining:
                _terminate_attributable_browser_processes(remaining)
        except BaseException as cleanup_error:
            cleanup_errors.append(str(cleanup_error))
        try:
            runtime_after = fingerprint_paths(runtime_roots)
            assert_fingerprints_equal(runtime_before, runtime_after)
        except BaseException as fingerprint_error:
            cleanup_errors.append(str(fingerprint_error))
        if cleanup_errors:
            acceptance_error = AcceptanceError(
                f"{error}; cleanup verification failed: "
                + "; ".join(cleanup_errors)
            )
        _write_sanitized_failure(error=acceptance_error, logs=logs)
        try:
            temporary.cleanup()
        except BaseException as cleanup_error:
            acceptance_error = AcceptanceError(
                f"{acceptance_error}; temporary cleanup failed: "
                f"{cleanup_error}"
            )
            _write_sanitized_failure(error=acceptance_error, logs=())
        raise acceptance_error


def main() -> int:
    try:
        summary = run_acceptance(
            DEFAULT_PROJECT_ROOT,
            DEFAULT_TEMP_PARENT,
        )
    except BaseException as error:
        print(
            json.dumps(
                {
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
                ensure_ascii=True,
            ),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(asdict(summary), ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
