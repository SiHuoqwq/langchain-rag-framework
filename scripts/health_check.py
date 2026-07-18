"""Offline-first environment health check for the RAG application."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rag.config.settings import Settings  # noqa: E402
from rag.embeddings import create_embedding_model  # noqa: E402
from rag.llms.deepseek import create_deepseek_llm  # noqa: E402
from rag.vectorstores import create_chroma_store  # noqa: E402


SUPPORTED_PYTHON = (3, 10, 11)
KNOWN_EMBEDDING_DIMENSIONS = {
    "BAAI/bge-small-zh-v1.5": 512,
}


class HealthReport:
    def __init__(self) -> None:
        self.failures: list[str] = []

    def check(self, name: str, operation: Callable[[], str]) -> None:
        try:
            detail = operation()
        except Exception as exc:
            self.failures.append(name)
            print(f"[FAIL] {name}: {type(exc).__name__}")
        else:
            print(f"[PASS] {name}: {detail}")

    @property
    def exit_code(self) -> int:
        return 0 if not self.failures else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-api",
        action="store_true",
        help="Perform one minimal DeepSeek API call. This may incur cost.",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow Hugging Face to download a missing Embedding model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = HealthReport()
    state: dict[str, object] = {}

    report.check("Python version", _check_python_version)

    def load_settings() -> str:
        settings = Settings()
        state["settings"] = settings
        # SecretStr is deliberately never converted to its plaintext value.
        return "required environment configuration is present"

    report.check("Environment configuration", load_settings)
    settings = state.get("settings")

    if isinstance(settings, Settings):
        report.check(
            "Chroma persistence directory",
            lambda: _check_writable_directory(settings.chroma_persist_directory),
        )

        def load_embedding() -> str:
            if not args.allow_model_download:
                _require_cached_huggingface_model(settings)
            model = create_embedding_model(settings)
            vector = model.embed_query("RAG health check")
            dimension = _validate_embedding_vector(vector)
            expected = KNOWN_EMBEDDING_DIMENSIONS.get(
                settings.embedding_model_name
            )
            if expected is not None and dimension != expected:
                raise ValueError(
                    "Configured Embedding dimension does not match the known model."
                )
            state["embedding_model"] = model
            state["embedding_dimension"] = dimension
            expected_text = f", expected {expected}" if expected is not None else ""
            return f"model loaded locally, dimension {dimension}{expected_text}"

        report.check("Embedding model", load_embedding)

        embedding_model = state.get("embedding_model")
        if embedding_model is not None:
            def check_collection() -> str:
                if _current_collection_exists(settings):
                    store = create_chroma_store(embedding_model, settings)
                    location = "configured Collection loaded"
                else:
                    preferred_parent = Path("D:/Codex/Temp")
                    temporary_parent = preferred_parent if preferred_parent.is_dir() else None
                    with tempfile.TemporaryDirectory(dir=temporary_parent) as directory:
                        temporary_store = create_chroma_store(
                            embedding_model,
                            settings,
                            collection_name="health-check",
                            persist_directory=directory,
                        )
                        try:
                            _validate_store_metadata(
                                temporary_store.collection_metadata,
                                settings,
                                state["embedding_dimension"],
                            )
                        finally:
                            temporary_store.close()
                    return "temporary Collection created; configured Collection absent"
                try:
                    count = store.count()
                    _validate_store_metadata(
                        store.collection_metadata,
                        settings,
                        state["embedding_dimension"],
                    )
                    return f"{location}, {count} Chunk(s), metadata compatible"
                finally:
                    store.close()

            report.check("Chroma Collection compatibility", check_collection)
        else:
            report.failures.append("Chroma Collection compatibility")
            print(
                "[FAIL] Chroma Collection compatibility: "
                "Embedding model was unavailable"
            )

        def create_llm_client() -> str:
            llm = create_deepseek_llm(settings)
            state["llm"] = llm
            return "DeepSeek client created without a network call"

        report.check("DeepSeek client", create_llm_client)

        if args.check_api:
            def check_api() -> str:
                llm = state.get("llm")
                if llm is None:
                    raise RuntimeError("DeepSeek client is unavailable.")
                response = llm.invoke("请只回复 OK。")
                if not str(getattr(response, "content", "")).strip():
                    raise ValueError("DeepSeek returned an empty response.")
                return "minimal paid API call succeeded"

            report.check("DeepSeek API", check_api)
        else:
            print("[SKIP] DeepSeek API: use --check-api to enable a paid network call")

    report.check("pip dependency consistency", _check_pip_dependencies)

    if report.exit_code == 0:
        print("Health check passed.")
    else:
        print(f"Health check failed: {len(report.failures)} check(s) failed.")
    return report.exit_code


def _check_python_version() -> str:
    actual = sys.version_info[:3]
    if actual != SUPPORTED_PYTHON:
        raise RuntimeError(
            "This project requires the Python version pinned by pyproject.toml."
        )
    return ".".join(str(part) for part in actual)


def _check_writable_directory(directory: Path) -> str:
    path = Path(directory).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise NotADirectoryError("Configured Chroma path is not a directory.")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path, delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(b"health-check")
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return "directory is writable"


def _require_cached_huggingface_model(settings: Settings) -> None:
    if settings.embedding_provider.casefold() != "huggingface":
        return
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=settings.embedding_model_name,
        cache_dir=settings.embedding_cache_folder,
        local_files_only=True,
    )


def _validate_embedding_vector(vector: object) -> int:
    if not isinstance(vector, list) or not vector:
        raise ValueError("Embedding model returned an empty or invalid vector.")
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("Embedding vector contains a non-numeric value.")
        if not math.isfinite(float(value)):
            raise ValueError("Embedding vector contains NaN or Infinity.")
    return len(vector)


def _current_collection_exists(settings: Settings) -> bool:
    database_file = settings.chroma_persist_directory / "chroma.sqlite3"
    if not database_file.is_file():
        return False
    import sqlite3

    connection = sqlite3.connect(
        f"file:{database_file.as_posix()}?mode=ro",
        uri=True,
    )
    try:
        row = connection.execute(
            "SELECT 1 FROM collections WHERE name = ? LIMIT 1",
            (settings.chroma_collection_name,),
        ).fetchone()
        return row is not None
    finally:
        connection.close()


def _validate_store_metadata(
    metadata: dict[str, object],
    settings: Settings,
    embedding_dimension: object,
) -> None:
    if metadata.get("embedding_model_name") != settings.embedding_model_name:
        raise ValueError("Collection model metadata mismatch.")
    if metadata.get("embedding_dimension") != embedding_dimension:
        raise ValueError("Collection dimension metadata mismatch.")


def _check_pip_dependencies() -> str:
    completed = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError("pip check reported dependency conflicts.")
    return "no broken requirements"


if __name__ == "__main__":
    raise SystemExit(main())
