"""Run the local, non-network release gate."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Iterable, Iterator, Mapping, Sequence

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility
    import tomli as tomllib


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
VERSION_RE = re.compile(r"\d+\.\d+\.\d+(?:[A-Za-z0-9.+-]*)?")
SECRET_VALUE_BYTES_RE = re.compile(
    rb"(?:sk-[A-Za-z0-9_-]{16,}|"
    rb"AKIA[0-9A-Z]{16}|"
    rb"AIza[0-9A-Za-z_-]{20,})"
)
SENSITIVE_NAME_RE = re.compile(
    r"(?:API_KEY|TOKEN|PASSWORD|SECRET|AUTHORIZATION)",
    re.IGNORECASE,
)
SAFE_PLACEHOLDERS = frozenset(
    {
        "test-only-api-key",
        "dummy-provider-key",
        "your_api_key_here",
        "your_deepseek_api_key",
        "fake-browser-only",
        "placeholder",
        "change-me",
        "changeme",
        "none",
        "null",
    }
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


class TrackedFileScanError(RuntimeError):
    def __init__(self, path: str) -> None:
        super().__init__(path)
        self.path = path


def _run_command(
    args: Sequence[str],
    *,
    cwd: Path = PROJECT_ROOT,
    environment: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if environment is not None:
        env.update(environment)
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


def _project_version(project_root: Path) -> str:
    with (project_root / "pyproject.toml").open("rb") as handle:
        data = tomllib.load(handle)
    version = data.get("project", {}).get("version")
    if not isinstance(version, str) or not VERSION_RE.fullmatch(version):
        raise ValueError("pyproject.toml has no valid project version")
    return version


def _extract_regex_version(path: Path, pattern: str) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(pattern, text, flags=re.MULTILINE)
    if not match:
        raise ValueError("active version marker is missing")
    return match.group("version")


def check_version_consistency(
    project_root: Path = PROJECT_ROOT,
) -> CheckResult:
    try:
        expected = _project_version(project_root)
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return CheckResult(
            "Version consistency",
            False,
            "pyproject.toml has no readable valid project version",
        )

    sources: list[tuple[str, object]] = []
    try:
        sources.append(
            (
                "app/api/main.py",
                _extract_regex_version(
                    project_root / "app/api/main.py",
                    r"""version\s*=\s*["'](?P<version>[^"']+)["']""",
                ),
            )
        )
        package = json.loads(
            (project_root / "frontend/package.json").read_text(
                encoding="utf-8"
            )
        )
        sources.append(("frontend/package.json", package["version"]))
        lock = json.loads(
            (project_root / "frontend/package-lock.json").read_text(
                encoding="utf-8"
            )
        )
        sources.append(("frontend/package-lock.json", lock["version"]))
        sources.append(
            (
                "frontend/package-lock.json",
                lock["packages"][""]["version"],
            )
        )
        sources.append(
            (
                "README.md",
                _extract_regex_version(
                    project_root / "README.md",
                    r"""当前版本：`v(?P<version>[^`]+)`""",
                ),
            )
        )
        sources.append(
            (
                "docs/manual-acceptance.md",
                _extract_regex_version(
                    project_root / "docs/manual-acceptance.md",
                    r"""^#\s+v(?P<version>\S+)""",
                ),
            )
        )
        pkg_info = (
            project_root
            / "src/langchain_rag_framework.egg-info/PKG-INFO"
        )
        if pkg_info.is_file():
            sources.append(
                (
                    "src/langchain_rag_framework.egg-info/PKG-INFO",
                    _extract_regex_version(
                        pkg_info,
                        r"""^Version:\s*(?P<version>\S+)""",
                    ),
                )
            )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        error_path = next(
            (
                path
                for path in (
                    "app/api/main.py",
                    "frontend/package.json",
                    "frontend/package-lock.json",
                    "README.md",
                    "docs/manual-acceptance.md",
                )
                if not (project_root / path).is_file()
            ),
            "an active version source",
        )
        return CheckResult(
            "Version consistency",
            False,
            f"unable to read {error_path}: {type(error).__name__}",
        )

    mismatches = sorted(
        {path for path, version in sources if version != expected}
    )
    return CheckResult(
        "Version consistency",
        not mismatches,
        (
            f"all active version sources match {expected}"
            if not mismatches
            else "version mismatch in " + ", ".join(mismatches)
        ),
    )


def _is_obvious_placeholder(value: str) -> bool:
    normalized = value.strip().strip("\"'").casefold()
    return (
        not normalized
        or normalized in SAFE_PLACEHOLDERS
        or (
            normalized.startswith("<")
            and normalized.endswith(">")
        )
        or (
            normalized.startswith("${")
            and normalized.endswith("}")
        )
    )


def _local_sensitive_values(
    project_root: Path,
    environment: Mapping[str, str],
) -> tuple[str, ...]:
    values: set[str] = set()
    for name, raw_value in environment.items():
        value = str(raw_value).strip().strip("\"'")
        if (
            SENSITIVE_NAME_RE.search(str(name))
            and not _is_obvious_placeholder(value)
        ):
            values.add(value)

    dotenv_path = project_root / ".env"
    if dotenv_path.is_file():
        try:
            dotenv_lines = dotenv_path.read_text(
                encoding="utf-8"
            ).splitlines()
        except (OSError, UnicodeDecodeError):
            dotenv_lines = []
        for line in dotenv_lines:
            match = re.match(
                r"^\s*(?:export\s+)?"
                r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
                r"\s*=\s*(?P<value>.*)\s*$",
                line,
            )
            if not match or not SENSITIVE_NAME_RE.search(match["name"]):
                continue
            value = match["value"].strip().strip("\"'")
            if not _is_obvious_placeholder(value):
                values.add(value)
    return tuple(sorted(values, key=lambda value: (-len(value), value)))


def _iter_tracked_text_lines(
    project_root: Path,
    tracked: Iterable[str],
) -> Iterator[tuple[str, int, bytes]]:
    root = project_root.resolve()
    for raw_path in tracked:
        normalized = str(raw_path).replace("\\", "/")
        while normalized.startswith("./"):
            normalized = normalized[2:]
        if any(
            normalized.startswith(directory)
            for directory in SENSITIVE_DIRS
        ):
            continue
        path = (root / normalized).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            raise TrackedFileScanError(normalized) from None
        try:
            if not path.is_file():
                continue
            with path.open("rb") as handle:
                for line_number, line in enumerate(handle, 1):
                    yield normalized, line_number, line
        except OSError:
            raise TrackedFileScanError(normalized) from None


def check_local_secret_leaks(
    project_root: Path,
    tracked: Iterable[str],
    *,
    environment: Mapping[str, str] | None = None,
) -> CheckResult:
    values = _local_sensitive_values(
        project_root.resolve(),
        os.environ if environment is None else environment,
    )
    if not values:
        return CheckResult(
            "Local secret leakage",
            True,
            "no non-placeholder local sensitive values to compare",
        )
    encoded_values = tuple(
        value.encode("utf-8") for value in values
    )
    locations: set[str] = set()
    try:
        for path, line_number, line in _iter_tracked_text_lines(
            project_root,
            tracked,
        ):
            if any(value in line for value in encoded_values):
                locations.add(f"{path}:{line_number}")
    except TrackedFileScanError as error:
        return CheckResult(
            "Local secret leakage",
            False,
            f"unable to scan tracked file: {error.path}",
        )
    return CheckResult(
        "Local secret leakage",
        not locations,
        (
            "no local sensitive value found in tracked text files"
            if not locations
            else "local sensitive value detected at "
            + ", ".join(sorted(locations))
        ),
    )


def check_suspected_secret_patterns(
    project_root: Path,
    tracked: Iterable[str],
) -> CheckResult:
    locations: list[str] = []
    try:
        for path, line_number, line in _iter_tracked_text_lines(
            project_root,
            tracked,
        ):
            if SECRET_VALUE_BYTES_RE.search(line):
                locations.append(f"{path}:{line_number}")
    except TrackedFileScanError as error:
        return CheckResult(
            "Suspected secret patterns",
            False,
            f"unable to scan tracked file: {error.path}",
        )
    return CheckResult(
        "Suspected secret patterns",
        not locations,
        (
            "no high-risk token pattern in non-runtime tracked files"
            if not locations
            else "high-risk token pattern detected at "
            + ", ".join(locations)
        ),
    )


def check_tracked_secret_values(
    project_root: Path,
    tracked: Iterable[str],
) -> CheckResult:
    """Compatibility wrapper for the renamed pattern layer."""
    return check_suspected_secret_patterns(project_root, tracked)


def build_isolated_health_environment(
    temp_root: Path,
) -> dict[str, str]:
    root = temp_root.resolve()
    chroma = root / "chroma"
    chroma.mkdir(parents=True, exist_ok=True)
    return {
        "RAG_RELEASE_CHECK_ROOT": str(root),
        "CHROMA_PERSIST_DIRECTORY": str(chroma),
        "DEEPSEEK_API_KEY": "test-only-api-key",
        "DEEPSEEK_MODEL": "deepseek-test-model",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def check_isolated_health(
    *,
    project_root: Path = PROJECT_ROOT,
    temp_parent: Path = Path("D:/Codex/Temp"),
) -> CheckResult:
    parent = temp_parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="rag-release-health-",
        dir=parent,
    ) as directory:
        environment = build_isolated_health_environment(Path(directory))
        result = _run_command(
            [PYTHON, "scripts\\health_check.py"],
            cwd=project_root,
            environment=environment,
        )
    return CheckResult(
        "Isolated health check",
        result.returncode == 0,
        (
            "passed with temporary Chroma and fake provider configuration"
            if result.returncode == 0
            else f"command exited with {result.returncode}"
        ),
    )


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
    results.append(check_version_consistency(project_root))
    if tracked is None:
        results.append(
            CheckResult(
                "Local secret leakage",
                False,
                "cannot verify without Git metadata",
            )
        )
        results.append(
            CheckResult(
                "Suspected secret patterns",
                False,
                "cannot verify without Git metadata",
            )
        )
    else:
        results.append(check_local_secret_leaks(project_root, tracked))
        results.append(
            check_suspected_secret_patterns(project_root, tracked)
        )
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
    results.append(check_isolated_health(project_root=project_root))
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
    try:
        version = _project_version(PROJECT_ROOT)
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        version = "unknown"
    print(f"Release check passed: local v{version} gate is green.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
