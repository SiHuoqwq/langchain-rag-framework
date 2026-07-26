"""Allowlisted conversion from core RAG models to API schemas."""

from pathlib import Path, PurePosixPath

from langchain_core.documents import Document

from app.api.schemas import ChatDocument, ChatResponse, ChatSource
from rag.chains import RagResult


def serialize_rag_result(
    result: RagResult,
    *,
    elapsed_ms: int,
) -> ChatResponse:
    used_ids = {id(document) for document in result.used_documents}
    source_by_document_id = {
        id(document): source
        for document, source in zip(
            result.used_documents,
            result.sources,
            strict=False,
        )
    }
    sources = [
        ChatSource(
            source_id=source.source_id,
            document_key=source.document_key,
            filename=_document_filename(document, source.document_key),
            page=source.page,
            chunk_index=source.chunk_index,
            start_index=source.start_index,
            content=document.page_content,
            used_in_prompt=True,
            distance=source.score,
        )
        for document, source in zip(
            result.used_documents,
            result.sources,
            strict=False,
        )
    ]
    retrieved = [
        _serialize_document(
            document,
            used=id(document) in used_ids,
            source=source_by_document_id.get(id(document)),
        )
        for document in result.retrieved_documents
    ]
    prompt_documents = [
        _serialize_document(
            document,
            used=True,
            source=source_by_document_id.get(id(document)),
        )
        for document in result.used_documents
    ]
    return ChatResponse(
        answer=result.answer,
        refused=result.refused_due_to_no_context,
        sources=sources,
        retrieved_documents=retrieved,
        prompt_documents=prompt_documents,
        elapsed_ms=max(0, elapsed_ms),
    )


def _serialize_document(document: Document, *, used: bool, source) -> ChatDocument:
    metadata = document.metadata
    document_key = _optional_text(metadata.get("document_key"))
    return ChatDocument(
        source_id=getattr(source, "source_id", None),
        document_key=document_key,
        filename=_document_filename(document, document_key),
        page=_optional_int(metadata.get("page")),
        chunk_index=_optional_int(metadata.get("chunk_index")),
        start_index=_optional_int(metadata.get("start_index")),
        content=document.page_content,
        used_in_prompt=used,
        distance=getattr(source, "score", None),
    )


def _document_filename(
    document: Document,
    document_key: str | None,
) -> str:
    original = _optional_text(document.metadata.get("original_filename"))
    if original is not None:
        return Path(original).name
    if document_key:
        return PurePosixPath(document_key).name or "unknown"
    source = _optional_text(document.metadata.get("source"))
    if source:
        return Path(source.replace("\\", "/")).name or "unknown"
    return "unknown"


def _optional_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


__all__ = ["serialize_rag_result"]
