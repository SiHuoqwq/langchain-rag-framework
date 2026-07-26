"""Logical knowledge document endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile, status

from app.api.dependencies import ApiServices, get_api_services
from app.api.document_application import InMemoryUpload, upload_document
from app.api.exceptions import ApiError, map_exception
from app.api.schemas import (
    DeleteDocumentResponse,
    DocumentInfo,
    DocumentListResponse,
    UploadDocumentResponse,
)


router = APIRouter()


@router.get("/documents", response_model=DocumentListResponse)
def list_documents(
    services: Annotated[ApiServices, Depends(get_api_services)],
) -> DocumentListResponse:
    try:
        documents = [
            DocumentInfo.from_logical_document(document)
            for document in services.documents.list_documents()
        ]
    except Exception as exc:
        raise map_exception(exc) from exc
    return DocumentListResponse(documents=documents, count=len(documents))


@router.post(
    "/documents/upload",
    response_model=UploadDocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload(
    file: Annotated[UploadFile, File(...)],
    services: Annotated[ApiServices, Depends(get_api_services)],
) -> UploadDocumentResponse:
    max_bytes = services.runtime.settings.max_upload_size_mb * 1024 * 1024
    try:
        payload = await file.read(max_bytes + 1)
        if len(payload) > max_bytes:
            raise ApiError(
                status_code=413,
                code="FILE_TOO_LARGE",
                message=(
                    "文件超过 "
                    f"{services.runtime.settings.max_upload_size_mb} MB 的上传限制。"
                ),
            )
        document = upload_document(
            services,
            InMemoryUpload(
                name=file.filename,
                type=file.content_type,
                content=payload,
            ),
        )
    except ApiError:
        raise
    except Exception as exc:
        raise map_exception(exc) from exc
    finally:
        await file.close()
    return UploadDocumentResponse(document=document)


@router.delete(
    "/documents/{document_key:path}",
    response_model=DeleteDocumentResponse,
)
def delete_document(
    document_key: str,
    services: Annotated[ApiServices, Depends(get_api_services)],
) -> DeleteDocumentResponse:
    try:
        result = services.documents.delete_document(document_key)
    except Exception as exc:
        raise map_exception(exc) from exc
    return DeleteDocumentResponse.from_result(result)
