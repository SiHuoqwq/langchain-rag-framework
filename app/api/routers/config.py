"""Allowlisted public configuration endpoint."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import ApiServices, get_api_services
from app.api.schemas import PublicConfigResponse


router = APIRouter()


@router.get("/config", response_model=PublicConfigResponse)
def public_config(
    services: Annotated[ApiServices, Depends(get_api_services)],
) -> PublicConfigResponse:
    settings = services.runtime.settings
    return PublicConfigResponse(
        retrieval_mode=settings.retriever_search_type,
        top_k=settings.retriever_top_k,
        chunk_size=settings.text_splitter_chunk_size,
        chunk_overlap=settings.text_splitter_chunk_overlap,
        context_budget=settings.rag_max_context_chars,
        max_cosine_distance=settings.retriever_max_distance,
        supported_file_types=["pdf", "txt", "markdown"],
        max_upload_size=settings.max_upload_size_mb * 1024 * 1024,
    )
