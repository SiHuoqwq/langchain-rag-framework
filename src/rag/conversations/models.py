"""Small immutable models for stateless conversational query handling."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """One bounded, untrusted history message supplied by the client."""

    role: Literal["user", "assistant"]
    content: str

    def __post_init__(self) -> None:
        if self.role not in {"user", "assistant"}:
            raise ValueError("Conversation role must be 'user' or 'assistant'.")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("Conversation content must be a non-empty string.")


@dataclass(frozen=True, slots=True)
class ContextualizedQuestion:
    """The retrieval query derived from the current question and history."""

    original_question: str
    retrieval_question: str
    used_history: bool


__all__ = ["ContextualizedQuestion", "ConversationTurn"]
