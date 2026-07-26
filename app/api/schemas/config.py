"""Allowlisted public configuration schema."""

from typing import Literal

from pydantic import BaseModel


class PublicConfigResponse(BaseModel):
    retrieval_mode: Literal["similarity", "mmr"]
    top_k: int
    chunk_size: int
    chunk_overlap: int
    context_budget: int
    max_cosine_distance: float | None
    supported_file_types: list[str]
    max_upload_size: int
