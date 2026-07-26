"""Central safe exception mapping for HTTP and SSE responses."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.ui_helpers import UploadValidationError
from rag.services import (
    DocumentNotFoundError,
    InvalidDocumentKeyError,
)


LOGGER = logging.getLogger(__name__)


class ApiError(Exception):
    """A safe structured error intended for an API client."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        details: Any = None,
    ) -> None:
        super().__init__(code)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


def error_payload(
    code: str,
    message: str,
    details: Any = None,
) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details,
        }
    }


def map_exception(error: BaseException) -> ApiError:
    """Map an exception chain without exposing its messages or stack trace."""

    if isinstance(error, ApiError):
        return error
    if isinstance(error, DocumentNotFoundError):
        return ApiError(
            status_code=404,
            code="DOCUMENT_NOT_FOUND",
            message="未找到指定文档。",
        )
    if isinstance(error, InvalidDocumentKeyError):
        return ApiError(
            status_code=400,
            code="INVALID_DOCUMENT_KEY",
            message="文档标识不合法。",
        )
    if isinstance(error, UploadValidationError):
        message = str(error)
        if "不支持" in message:
            return ApiError(
                status_code=415,
                code="UNSUPPORTED_FILE_TYPE",
                message=message,
            )
        if "空文件" in message:
            return ApiError(
                status_code=400,
                code="EMPTY_FILE",
                message=message,
            )
        if "超过" in message:
            return ApiError(
                status_code=413,
                code="FILE_TOO_LARGE",
                message=message,
            )
        return ApiError(
            status_code=400,
            code="INVALID_UPLOAD",
            message=message,
        )

    type_names = _exception_type_names(error)
    if "EmbeddingInputTooLongError" in type_names:
        return ApiError(
            status_code=422,
            code="EMBEDDING_INPUT_TOO_LONG",
            message="文档切分结果超过 Embedding 模型输入限制。",
        )
    if any("Chroma" in name or "VectorStore" in name for name in type_names):
        return ApiError(
            status_code=503,
            code="VECTOR_STORE_UNAVAILABLE",
            message="向量知识库暂时不可用。",
        )
    if {"APITimeoutError", "TimeoutError"} & type_names:
        return ApiError(
            status_code=504,
            code="LLM_TIMEOUT",
            message="模型服务响应超时，请稍后重试。",
        )
    if {"AuthenticationError", "PermissionDeniedError"} & type_names:
        return ApiError(
            status_code=502,
            code="LLM_AUTHENTICATION_FAILED",
            message="模型服务鉴权失败，请联系管理员检查配置。",
        )
    if "RateLimitError" in type_names:
        return ApiError(
            status_code=503,
            code="LLM_RATE_LIMITED",
            message="模型服务繁忙或额度不足，请稍后重试。",
        )
    if {"UnsupportedDocumentTypeError", "PdfReadError"} & type_names:
        return ApiError(
            status_code=422,
            code="DOCUMENT_PARSE_FAILED",
            message="文档格式不受支持或无法完成解析。",
        )
    if "IngestionServiceError" in type_names:
        return ApiError(
            status_code=422,
            code="DOCUMENT_INGESTION_FAILED",
            message="文档处理失败，请检查文件内容后重试。",
        )
    if "QueryServiceError" in type_names:
        return ApiError(
            status_code=502,
            code="RAG_QUERY_FAILED",
            message="问答服务暂时不可用，请稍后重试。",
        )
    return ApiError(
        status_code=500,
        code="INTERNAL_ERROR",
        message="服务器内部错误，请稍后重试。",
    )


def install_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def handle_api_error(
        request: Request,
        error: ApiError,
    ) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=error.status_code,
            content=error_payload(error.code, error.message, error.details),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        del request
        details = [
            {
                "field": ".".join(str(part) for part in item["loc"][1:]),
                "message": item["msg"],
            }
            for item in error.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=error_payload(
                "REQUEST_VALIDATION_ERROR",
                "请求参数不合法。",
                details,
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unknown_error(
        request: Request,
        error: Exception,
    ) -> JSONResponse:
        mapped = map_exception(error)
        LOGGER.error(
            "API request failed path=%s error_type=%s mapped_code=%s",
            request.url.path,
            type(error).__name__,
            mapped.code,
        )
        return JSONResponse(
            status_code=mapped.status_code,
            content=error_payload(
                mapped.code,
                mapped.message,
                mapped.details,
            ),
        )


def _exception_type_names(error: BaseException) -> set[str]:
    names: set[str] = set()
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen and len(seen) < 12:
        seen.add(id(current))
        names.add(type(current).__name__)
        current = current.__cause__ or current.__context__
    return names


__all__ = [
    "ApiError",
    "error_payload",
    "install_exception_handlers",
    "map_exception",
]
