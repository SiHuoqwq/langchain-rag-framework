"""Public stateless chat schemas with curated source Metadata."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


MAX_API_TOP_K = 20


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    retrieval_mode: Literal["similarity", "mmr"] | None = None
    top_k: int | None = Field(default=None, ge=1, le=MAX_API_TOP_K)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("question must not be empty.")
        return normalized


class ChatSource(BaseModel):
    source_id: str
    document_key: str | None
    filename: str
    page: int | None
    chunk_index: int | None
    start_index: int | None
    content: str
    used_in_prompt: bool
    distance: float | None


class ChatDocument(BaseModel):
    source_id: str | None
    document_key: str | None
    filename: str
    page: int | None
    chunk_index: int | None
    start_index: int | None
    content: str
    used_in_prompt: bool
    distance: float | None


class ChatResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[ChatSource]
    retrieved_documents: list[ChatDocument]
    prompt_documents: list[ChatDocument]
    elapsed_ms: int
