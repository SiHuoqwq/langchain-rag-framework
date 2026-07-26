"""Application-facing Ingestion and Query Services."""

from rag.services.document_service import (
    DocumentDeleteResult,
    DocumentNotFoundError,
    DocumentService,
    DocumentServiceError,
    InvalidDocumentKeyError,
    LogicalDocument,
    validate_document_key,
)
from rag.services.ingestion_service import IngestionService, IngestionServiceError
from rag.services.models import IngestionResult, IngestionStatus
from rag.services.query_service import (
    QueryService,
    QueryServiceError,
    create_query_service,
)

__all__ = [
    "DocumentDeleteResult",
    "DocumentNotFoundError",
    "DocumentService",
    "DocumentServiceError",
    "InvalidDocumentKeyError",
    "LogicalDocument",
    "IngestionResult",
    "IngestionService",
    "IngestionServiceError",
    "IngestionStatus",
    "QueryService",
    "QueryServiceError",
    "create_query_service",
    "validate_document_key",
]
