"""FastAPI lifespan resources and request-scoped service construction."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable

from fastapi import Request
from langchain_core.runnables import RunnableLambda

from app.runtime import (
    DEFAULT_UPLOAD_DIRECTORY,
    AppRuntime,
    create_app_runtime,
)
from rag.config.settings import RetrieverSettings
from rag.retrievers import create_retriever, search_with_scores
from rag.services import DocumentService, QueryService

from app.api.exceptions import ApiError


RuntimeFactory = Callable[[], Any]
QueryServiceFactory = Callable[[Any, str, int], QueryService]


@dataclass(slots=True)
class ApiServices:
    runtime: Any
    documents: DocumentService
    query_service_factory: QueryServiceFactory
    upload_directory: Path

    def create_query_service(
        self,
        retrieval_mode: str,
        top_k: int,
    ) -> QueryService:
        return self.query_service_factory(
            self.runtime,
            retrieval_mode,
            top_k,
        )


def create_api_services(
    *,
    runtime: Any,
    query_service_factory: QueryServiceFactory,
    upload_directory: str | Path,
) -> ApiServices:
    resolved_upload_directory = Path(upload_directory).expanduser().resolve()
    return ApiServices(
        runtime=runtime,
        documents=DocumentService(
            vector_store=runtime.vector_store,
            upload_directory=resolved_upload_directory,
        ),
        query_service_factory=query_service_factory,
        upload_directory=resolved_upload_directory,
    )


def create_request_query_service(
    runtime: AppRuntime,
    retrieval_mode: str,
    top_k: int,
) -> QueryService:
    settings = runtime.settings
    if retrieval_mode == "similarity":
        retrieve = partial(
            search_with_scores,
            runtime.vector_store,
            top_k=top_k,
            max_distance=settings.retriever_max_distance,
        )
        retriever = RunnableLambda(retrieve)
    else:
        request_settings = RetrieverSettings(
            RETRIEVER_SEARCH_TYPE="mmr",
            RETRIEVER_TOP_K=top_k,
            RETRIEVER_FETCH_K=max(settings.retriever_fetch_k, top_k),
            RETRIEVER_MMR_LAMBDA_MULT=settings.retriever_mmr_lambda_mult,
            RETRIEVER_MAX_DISTANCE=None,
            _env_file=None,
        )
        retriever = create_retriever(
            runtime.vector_store,
            request_settings,
        )
    return QueryService(
        retriever=retriever,
        llm=runtime.llm,
        settings=settings,
    )


def get_api_services(request: Request) -> ApiServices:
    services = getattr(request.app.state, "api_services", None)
    if isinstance(services, ApiServices):
        return services
    raise ApiError(
        status_code=503,
        code="SERVICE_UNAVAILABLE",
        message="RAG 服务尚未完成初始化。",
    )


__all__ = [
    "ApiServices",
    "DEFAULT_UPLOAD_DIRECTORY",
    "QueryServiceFactory",
    "RuntimeFactory",
    "create_api_services",
    "create_app_runtime",
    "create_request_query_service",
    "get_api_services",
]
