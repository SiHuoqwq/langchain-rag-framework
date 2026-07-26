"""FastAPI application factory and production ASGI entry point."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.dependencies import (
    DEFAULT_UPLOAD_DIRECTORY,
    QueryServiceFactory,
    RuntimeFactory,
    create_api_services,
    create_app_runtime,
    create_request_query_service,
)
from app.api.exceptions import install_exception_handlers
from app.api.routers import chat, config, documents, health
from rag.config.settings import ApiSettings, get_api_settings


def create_app(
    *,
    runtime_factory: RuntimeFactory = create_app_runtime,
    query_service_factory: QueryServiceFactory = create_request_query_service,
    upload_directory: str | Path = DEFAULT_UPLOAD_DIRECTORY,
    api_settings: ApiSettings | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        runtime = None
        try:
            runtime = runtime_factory()
            application.state.api_services = create_api_services(
                runtime=runtime,
                query_service_factory=query_service_factory,
                upload_directory=upload_directory,
            )
            application.state.runtime_error_type = None
        except Exception as exc:
            application.state.api_services = None
            application.state.runtime_error_type = type(exc).__name__
        try:
            yield
        finally:
            if runtime is not None:
                close = getattr(runtime, "close", None)
                if callable(close):
                    close()
            application.state.api_services = None

    application = FastAPI(
        title="LangChain RAG Workbench API",
        version="0.1.0",
        lifespan=lifespan,
    )
    # API-only settings do not require an LLM key and do not initialize models.
    settings = api_settings or get_api_settings()

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=settings.api_cors_allow_credentials,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )
    install_exception_handlers(application)
    for router in (
        health.router,
        documents.router,
        chat.router,
        config.router,
    ):
        application.include_router(router, prefix="/api")
    return application


app = create_app()
