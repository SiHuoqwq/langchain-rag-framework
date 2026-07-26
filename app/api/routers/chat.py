"""Stateless non-streaming and SSE RAG endpoints."""

from collections.abc import Iterator
import json
from time import perf_counter
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.api.dependencies import ApiServices, get_api_services
from app.api.exceptions import ApiError, error_payload, map_exception
from app.api.schemas import ChatRequest, ChatResponse
from app.api.serialization import serialize_rag_result
from rag.conversations import ConversationTurn


router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    services: Annotated[ApiServices, Depends(get_api_services)],
) -> ChatResponse:
    mode, top_k = _resolve_options(body, services)
    history = _conversation_history(body, services)
    query_service = services.create_query_service(mode, top_k)
    started = perf_counter()
    try:
        result = query_service.ask(
            body.question,
            history=history,
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    return serialize_rag_result(
        result,
        elapsed_ms=_elapsed_ms(started),
    )


@router.post("/chat/stream")
def chat_stream(
    body: ChatRequest,
    services: Annotated[ApiServices, Depends(get_api_services)],
) -> StreamingResponse:
    mode, top_k = _resolve_options(body, services)
    history = _conversation_history(body, services)

    def generate() -> Iterator[str]:
        started = perf_counter()
        yield _sse("status", {"stage": "retrieving"})
        try:
            query_service = services.create_query_service(mode, top_k)
            final_result = None
            for event in query_service.stream(
                body.question,
                history=history,
            ):
                if event.type == "token":
                    yield _sse("token", {"content": event.content})
                elif event.type == "done":
                    final_result = event.result
            if final_result is None:
                raise RuntimeError("RAG stream ended without a final result.")
            response = serialize_rag_result(
                final_result,
                elapsed_ms=_elapsed_ms(started),
            )
            yield _sse(
                "sources",
                {
                    "sources": [
                        source.model_dump(mode="json")
                        for source in response.sources
                    ]
                },
            )
            yield _sse(
                "done",
                {
                    "refused": response.refused,
                    "elapsed_ms": response.elapsed_ms,
                },
            )
        except GeneratorExit:
            raise
        except Exception as exc:
            mapped = map_exception(exc)
            yield _sse(
                "error",
                error_payload(
                    mapped.code,
                    mapped.message,
                    mapped.details,
                ),
            )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _resolve_options(
    body: ChatRequest,
    services: ApiServices,
) -> tuple[str, int]:
    settings = services.runtime.settings
    return (
        body.retrieval_mode or settings.retriever_search_type,
        body.top_k or settings.retriever_top_k,
    )


def _elapsed_ms(started: float) -> int:
    return max(0, round((perf_counter() - started) * 1000))


def _conversation_history(
    body: ChatRequest,
    services: ApiServices,
) -> tuple[ConversationTurn, ...]:
    settings = services.runtime.settings
    if (
        len(body.history) > settings.chat_history_max_messages
        or sum(len(message.content) for message in body.history)
        > settings.chat_history_max_chars
    ):
        raise ApiError(
            status_code=422,
            code="CHAT_HISTORY_LIMIT_EXCEEDED",
            message="对话历史超过当前服务配置的长度限制。",
        )
    return tuple(
        ConversationTurn(role=message.role, content=message.content)
        for message in body.history
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    encoded = json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"event: {event}\ndata: {encoded}\n\n"
