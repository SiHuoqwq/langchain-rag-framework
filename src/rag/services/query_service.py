"""Stable application-facing query orchestration around one injected RAG Chain."""

from collections.abc import Iterator, Sequence
from typing import Any

from rag.chains import RagChain, RagResult, RagStreamEvent, create_rag_chain
from rag.config.settings import RagSettings, get_rag_settings
from rag.conversations import (
    ConversationContextualizer,
    ConversationTurn,
)


class QueryServiceError(RuntimeError):
    """Raised when the injected RAG Chain fails to answer a valid question."""


class QueryService:
    """Expose a stable ``ask`` API without rebuilding dependencies per request."""

    def __init__(
        self,
        *,
        rag_chain: Any | None = None,
        retriever: Any | None = None,
        llm: Any | None = None,
        settings: RagSettings | None = None,
        contextualizer: Any | None = None,
    ) -> None:
        if rag_chain is not None and (retriever is not None or llm is not None):
            raise ValueError(
                "Provide either rag_chain or retriever+llm, not both."
            )
        resolved_settings = settings or get_rag_settings()
        if not isinstance(resolved_settings, RagSettings):
            raise TypeError("settings must be a RagSettings instance.")

        if rag_chain is None:
            if retriever is None or llm is None:
                raise ValueError(
                    "QueryService requires an injected rag_chain or both "
                    "retriever and llm."
                )
            rag_chain = create_rag_chain(
                retriever,
                llm,
                settings=resolved_settings,
            )
        elif not callable(getattr(rag_chain, "invoke", None)):
            raise TypeError("rag_chain must provide an invoke() method.")

        self.rag_chain = rag_chain
        if contextualizer is None:
            contextualizer = ConversationContextualizer(
                llm=llm,
                enabled=(
                    resolved_settings.chat_history_contextualization_enabled
                    and llm is not None
                ),
            )
        elif not callable(getattr(contextualizer, "contextualize", None)):
            raise TypeError("contextualizer must provide contextualize().")
        self.contextualizer = contextualizer

    def ask(
        self,
        question: str,
        *,
        history: Sequence[ConversationTurn] = (),
    ) -> RagResult:
        """Ask one question through the already-created RAG Chain."""

        chain_input = self._build_chain_input(question, history)
        try:
            result = self.rag_chain.invoke(chain_input)
        except Exception as exc:
            raise QueryServiceError(
                f"RAG query failed: {type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(result, RagResult):
            raise QueryServiceError(
                "Injected RAG Chain returned an unexpected result type."
            )
        return result

    def stream(
        self,
        question: str,
        *,
        history: Sequence[ConversationTurn] = (),
    ) -> Iterator[RagStreamEvent]:
        """Yield native LLM chunks and one final structured RAG result."""

        chain_input = self._build_chain_input(question, history)
        stream_answer = getattr(self.rag_chain, "stream_answer", None)
        if not callable(stream_answer):
            raise QueryServiceError(
                "Injected RAG Chain does not support native streaming."
            )
        try:
            for event in stream_answer(chain_input):
                if not isinstance(event, RagStreamEvent):
                    raise TypeError(
                        "Injected RAG Chain returned an unexpected stream event."
                    )
                yield event
        except QueryServiceError:
            raise
        except Exception as exc:
            raise QueryServiceError(
                f"RAG stream failed: {type(exc).__name__}: {exc}"
            ) from exc

    def _build_chain_input(
        self,
        question: str,
        history: Sequence[ConversationTurn],
    ) -> dict[str, object]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        turns = tuple(history)
        if not all(isinstance(turn, ConversationTurn) for turn in turns):
            raise TypeError("history must contain ConversationTurn values.")
        contextualized = self.contextualizer.contextualize(question, turns)
        return {
            "question": contextualized.original_question,
            "retrieval_question": contextualized.retrieval_question,
            "contextualization_used": contextualized.used_history,
        }


def create_query_service(
    *,
    rag_chain: Any | None = None,
    retriever: Any | None = None,
    llm: Any | None = None,
    settings: RagSettings | None = None,
    contextualizer: Any | None = None,
) -> QueryService:
    """Create one reusable QueryService instance."""

    return QueryService(
        rag_chain=rag_chain,
        retriever=retriever,
        llm=llm,
        settings=settings,
        contextualizer=contextualizer,
    )


__all__ = ["QueryService", "QueryServiceError", "create_query_service"]
