"""Public chat schemas for bounded client-supplied history and safe sources."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


MAX_API_TOP_K = 20
MAX_CHAT_HISTORY_MESSAGES = 6
MAX_CHAT_HISTORY_CHARS = 6000
MAX_CHAT_HISTORY_MESSAGE_CHARS = 6000


class ChatHistoryMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(
        min_length=1,
        max_length=MAX_CHAT_HISTORY_MESSAGE_CHARS,
    )

    @field_validator("content")
    @classmethod
    def strip_content(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("history content must not be empty.")
        return normalized


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=8000)
    history: list[ChatHistoryMessage] = Field(
        default_factory=list,
        max_length=MAX_CHAT_HISTORY_MESSAGES,
    )
    retrieval_mode: Literal["similarity", "mmr"] | None = None
    top_k: int | None = Field(default=None, ge=1, le=MAX_API_TOP_K)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("question must not be empty.")
        return normalized

    @model_validator(mode="after")
    def validate_history_character_budget(self) -> "ChatRequest":
        total_chars = sum(len(message.content) for message in self.history)
        if total_chars > MAX_CHAT_HISTORY_CHARS:
            raise ValueError(
                "history exceeds the maximum total character budget."
            )
        return self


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
