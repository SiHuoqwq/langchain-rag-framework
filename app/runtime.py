"""Cached Streamlit application runtime and thin UI use-case adapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from app.ui_helpers import SavedUpload, UploadedFileLike, save_uploaded_file
from rag.chains import RagResult
from rag.config.settings import PROJECT_ROOT, Settings, get_settings
from rag.embeddings import create_embedding_model
from rag.llms.deepseek import create_deepseek_llm
from rag.retrievers import create_retriever
from rag.services import IngestionResult, IngestionService, QueryService
from rag.vectorstores import create_chroma_store


DEFAULT_UPLOAD_DIRECTORY = (PROJECT_ROOT / "data" / "uploads").resolve()


class AppRuntimeError(RuntimeError):
    """Raised when cached application resources cannot be initialized."""


@dataclass(slots=True)
class AppRuntime:
    """Long-lived dependencies owned by the Streamlit application runtime."""

    settings: Settings
    embedding_model: Any
    vector_store: Any
    retriever: Any
    llm: Any
    ingestion_service: IngestionService
    query_service: QueryService

    def close(self) -> None:
        """Close the owned VectorStore when the hosting process shuts down."""

        close = getattr(self.vector_store, "close", None)
        if callable(close):
            close()


@dataclass(frozen=True, slots=True)
class UploadIngestionOutcome:
    """Pair safe upload metadata with the structured ingestion result."""

    upload: SavedUpload
    result: IngestionResult


def create_app_runtime(settings: Settings | None = None) -> AppRuntime:
    """Build all expensive application resources exactly once per cache entry."""

    vector_store: Any | None = None
    close_error_type: str | None = None
    try:
        resolved_settings = settings or get_settings()
        if not isinstance(resolved_settings, Settings):
            raise TypeError("settings must be a Settings instance.")
        embedding_model = create_embedding_model(resolved_settings)
        vector_store = create_chroma_store(
            embedding_model,
            resolved_settings,
        )
        retriever = create_retriever(vector_store, resolved_settings)
        llm = create_deepseek_llm(resolved_settings)
        ingestion_service = IngestionService(
            embedding_model=embedding_model,
            vector_store=vector_store,
            settings=resolved_settings,
        )
        query_service = QueryService(
            retriever=retriever,
            llm=llm,
            settings=resolved_settings,
        )
        return AppRuntime(
            settings=resolved_settings,
            embedding_model=embedding_model,
            vector_store=vector_store,
            retriever=retriever,
            llm=llm,
            ingestion_service=ingestion_service,
            query_service=query_service,
        )
    except Exception as exc:
        if vector_store is not None:
            close = getattr(vector_store, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as close_exc:
                    close_error_type = type(close_exc).__name__
        close_context = (
            f" VectorStore cleanup also failed ({close_error_type})."
            if close_error_type is not None
            else ""
        )
        raise AppRuntimeError(
            f"Failed to initialize AppRuntime ({type(exc).__name__})."
            f"{close_context}"
        ) from exc


@st.cache_resource(show_spinner=False)
def get_app_runtime() -> AppRuntime:
    """Return the process-cached runtime used across Streamlit reruns."""

    return create_app_runtime()


def ingest_uploaded_file(
    runtime: AppRuntime,
    uploaded_file: UploadedFileLike,
    *,
    upload_directory: str | Path = DEFAULT_UPLOAD_DIRECTORY,
) -> UploadIngestionOutcome:
    """Persist one upload safely, then replace its logical knowledge document."""

    if not isinstance(runtime, AppRuntime):
        raise TypeError("runtime must be an AppRuntime.")
    saved = save_uploaded_file(
        uploaded_file,
        upload_directory,
        max_size_mb=runtime.settings.max_upload_size_mb,
    )
    result = runtime.ingestion_service.ingest_file(
        saved.path,
        document_key=saved.document_key,
        replace_existing=True,
    )
    return UploadIngestionOutcome(upload=saved, result=result)


def ask_runtime(runtime: AppRuntime, question: str) -> RagResult:
    """Delegate one stateless question to the already-created QueryService."""

    if not isinstance(runtime, AppRuntime):
        raise TypeError("runtime must be an AppRuntime.")
    return runtime.query_service.ask(question)


__all__ = [
    "AppRuntime",
    "AppRuntimeError",
    "DEFAULT_UPLOAD_DIRECTORY",
    "UploadIngestionOutcome",
    "ask_runtime",
    "create_app_runtime",
    "get_app_runtime",
    "ingest_uploaded_file",
]
