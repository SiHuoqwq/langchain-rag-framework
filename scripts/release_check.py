"""Run the local, non-network release gate for v0.1.0."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
SENSITIVE_DIRS = (
    "data/chroma/",
    "data/chroma-backups/",
    "data/chroma-rebuild-",
    "data/uploads/",
)
FORBIDDEN_CAPABILITIES = ("OCR", "Agent", "Reranker", "Hybrid Search", "多用户权限")
POSITIVE_CLAIM_RE = re.compile(r"(?:已实现|支持|提供|集成|实现|implemented|supports?)")
NEGATION_RE = re.compile(r"(?:不|未|尚未|没有|暂不|not|without|future)")
SECRET_VALUE_RE = re.compile(r"(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,})")


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def _run_command(args: Sequence[str], *, cwd: Path = PROJECT_ROOT) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(cwd / "src"), str(cwd), env.get("PYTHONPATH", "")]
    ).strip(os.pathsep)
    return subprocess.run(
        list(args),
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _tracked_files(project_root: Path = PROJECT_ROOT) -> tuple[list[str] | None, str | None]:
    result = _run_command(["git", "ls-files", "-z"], cwd=project_root)
    if result.returncode != 0:
        return None, "Git repository is unavailable; tracked-file safety checks cannot be verified."
    return [item for item in result.stdout.split("\x00") if item], None


def check_tracked_files(tracked_files: Iterable[str]) -> list[CheckResult]:
    normalized_files = []
    for path in tracked_files:
        normalized = str(path).replace("\\", "/")
        while normalized.startswith("./"):
            normalized = normalized[2:]
        normalized_files.append(normalized)
    files = set(normalized_files)
    tracked_env = ".env" in files or any(
        path.startswith(".env.") and path != ".env.example" for path in files
    )
    tracked_runtime = any(
        path.startswith(directory) for path in files for directory in SENSITIVE_DIRS
    )
    return [
        CheckResult(
            "Tracked secrets",
            not tracked_env,
            "no tracked .env override" if not tracked_env else "a .env override is tracked",
        ),
        CheckResult(
            "Tracked runtime data",
            not tracked_runtime,
            "no tracked Chroma/uploads content" if not tracked_runtime else "runtime data is tracked",
        ),
    ]


def check_env_example(path: Path = PROJECT_ROOT / ".env.example") -> CheckResult:
    if not path.is_file():
        return CheckResult(".env.example safety", False, ".env.example is missing")
    text = path.read_text(encoding="utf-8")
    if SECRET_VALUE_RE.search(text):
        return CheckResult(".env.example safety", False, "a secret-like value was detected")
    return CheckResult(".env.example safety", True, "no secret-like value detected")


def check_docs_for_false_claims(project_root: Path = PROJECT_ROOT) -> CheckResult:
    files = [project_root / "README.md", *sorted((project_root / "docs").glob("*.md"))]
    for path in files:
        if not path.is_file():
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for capability in FORBIDDEN_CAPABILITIES:
                if capability.casefold() not in line.casefold():
                    continue
                claim = POSITIVE_CLAIM_RE.search(line)
                if claim and not NEGATION_RE.search(line[: claim.start()]):
                    return CheckResult(
                        "Documentation capability claims",
                        False,
                        f"possible unsupported claim in {path.name}:{line_number}",
                    )
    return CheckResult("Documentation capability claims", True, "no unsupported positive claims found")


def check_readme_start_commands(path: Path = PROJECT_ROOT / "README.md") -> CheckResult:
    if not path.is_file():
        return CheckResult("README startup commands", False, "README.md is missing")
    text = path.read_text(encoding="utf-8")
    normalized_text = text.casefold().replace("\\", "/")
    required = (
        "streamlit",
        "app/streamlit_app.py",
        "uvicorn",
        "app.api.main:app",
        "scripts/health_check.py",
    )
    missing = [item for item in required if item.casefold() not in normalized_text]
    return CheckResult(
        "README startup commands",
        not missing,
        "required commands present" if not missing else "missing documented command(s)",
    )


def _command_check(name: str, args: Sequence[str]) -> CheckResult:
    result = _run_command(args)
    return CheckResult(
        name,
        result.returncode == 0,
        "passed" if result.returncode == 0 else f"command exited with {result.returncode}",
    )


def run_release_checks(project_root: Path = PROJECT_ROOT) -> list[CheckResult]:
    results: list[CheckResult] = []
    tracked, git_error = _tracked_files(project_root)
    if git_error:
        results.append(CheckResult("Git repository", False, git_error))
        results.extend(
            [
                CheckResult("Tracked secrets", False, "cannot verify without Git metadata"),
                CheckResult("Tracked runtime data", False, "cannot verify without Git metadata"),
            ]
        )
    else:
        results.append(CheckResult("Git repository", True, "repository available"))
        results.extend(check_tracked_files(tracked or []))

    results.append(check_env_example(project_root / ".env.example"))
    results.append(
        _command_check(
            "Python compileall",
            [PYTHON, "-m", "compileall", "-q", "app", "src", "scripts", "tests"],
        )
    )
    results.append(
        _command_check(
            "Unit tests",
            [PYTHON, "-m", "unittest", "discover", "-s", "tests\\unit", "-p", "test_*.py"],
        )
    )
    results.append(
        _command_check(
            "Default integration tests",
            [PYTHON, "-m", "unittest", "discover", "-s", "tests\\integration", "-p", "test_*.py"],
        )
    )
    results.append(
        _command_check(
            "E2E tests",
            [PYTHON, "-m", "unittest", "discover", "-s", "tests\\e2e", "-p", "test_*.py"],
        )
    )
    results.append(
        _command_check(
            "FastAPI tests",
            [PYTHON, "-m", "unittest", "discover", "-s", "tests\\api", "-p", "test_*.py"],
        )
    )
    results.append(_command_check("pip check", [PYTHON, "-m", "pip", "check"]))
    results.append(_command_check("Default health check", [PYTHON, "scripts\\health_check.py"]))
    results.append(_command_check("Fake smoke test", [PYTHON, "scripts\\smoke_test.py"]))
    results.append(check_readme_start_commands(project_root / "README.md"))
    results.append(check_docs_for_false_claims(project_root))
    return results


def main() -> int:
    results = run_release_checks()
    for result in results:
        marker = "PASS" if result.passed else "FAIL"
        print(f"[{marker}] {result.name}: {result.detail}")
    failed = sum(not result.passed for result in results)
    if failed:
        print(f"Release check failed: {failed} check(s) failed.")
        return 1
    print("Release check passed: local v0.1.0 gate is green.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
