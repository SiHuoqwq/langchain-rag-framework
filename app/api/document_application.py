"""Upload orchestration that delegates document processing to core Services."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any

from app.api.exceptions import ApiError, map_exception
from app.api.schemas import DocumentInfo
from app.api.dependencies import ApiServices
from app.ui_helpers import save_uploaded_file
from rag.services import DocumentNotFoundError, IngestionStatus


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class InMemoryUpload:
    name: str | None
    type: str | None
    content: bytes

    @property
    def size(self) -> int:
        return len(self.content)

    def getvalue(self) -> bytes:
        return self.content


def upload_document(
    services: ApiServices,
    upload: InMemoryUpload,
) -> DocumentInfo:
    """Save, ingest, and safely finalize one logical document replacement."""

    saved = save_uploaded_file(
        upload,
        services.upload_directory,
        max_size_mb=services.runtime.settings.max_upload_size_mb,
    )
    existing_chunks = services.runtime.vector_store.get_documents_by_filter(
        {"document_key": saved.document_key}
    )
    old_sources = services.documents.safe_source_paths(existing_chunks)
    try:
        created_at = _existing_created_at(services, saved.document_key)
        now = datetime.now(timezone.utc).isoformat()
        result = services.runtime.ingestion_service.ingest_file(
            saved.path,
            document_key=saved.document_key,
            replace_existing=True,
            document_metadata={
                "original_filename": saved.original_filename,
                "file_size": saved.size_bytes,
                "created_at": created_at or now,
                "updated_at": now,
                "status": "ready",
            },
        )
        if result.status not in {
            IngestionStatus.SUCCESS.value,
            IngestionStatus.PARTIAL_SUCCESS.value,
        }:
            raise ApiError(
                status_code=422,
                code="DOCUMENT_CONTENT_REJECTED",
                message="文档没有可用于知识库的有效内容。",
            )
        document = services.documents.get_document(saved.document_key)
    except Exception as exc:
        saved.path.unlink(missing_ok=True)
        if isinstance(exc, ApiError):
            raise
        raise map_exception(exc) from exc

    for source in old_sources:
        if source == saved.path:
            continue
        try:
            source.unlink(missing_ok=True)
        except OSError:
            LOGGER.warning(
                "Obsolete upload cleanup failed error_type=OSError"
            )
    return DocumentInfo.from_logical_document(document)


def _existing_created_at(
    services: ApiServices,
    document_key: str,
) -> str | None:
    try:
        return services.documents.get_document(document_key).created_at
    except DocumentNotFoundError:
        return None


__all__ = ["InMemoryUpload", "upload_document"]
