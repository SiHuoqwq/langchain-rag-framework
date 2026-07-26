"""Public document lifecycle schemas."""

from pydantic import BaseModel, ConfigDict

from rag.services import DocumentDeleteResult, LogicalDocument


class DocumentInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_key: str
    original_filename: str
    file_type: str
    file_size: int | None
    chunk_count: int
    created_at: str
    updated_at: str
    status: str

    @classmethod
    def from_logical_document(cls, value: LogicalDocument) -> "DocumentInfo":
        return cls.model_validate(value)


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    count: int


class UploadDocumentResponse(BaseModel):
    success: bool = True
    document: DocumentInfo


class DeleteDocumentResponse(BaseModel):
    success: bool = True
    document_key: str
    deleted_chunk_count: int
    deleted_file_count: int

    @classmethod
    def from_result(
        cls,
        value: DocumentDeleteResult,
    ) -> "DeleteDocumentResponse":
        return cls(
            document_key=value.document_key,
            deleted_chunk_count=value.deleted_chunk_count,
            deleted_file_count=value.deleted_file_count,
        )
