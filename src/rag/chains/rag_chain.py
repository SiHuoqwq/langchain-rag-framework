"""LCEL RAG Chain composition with deterministic provenance handling."""

from collections.abc import Iterator, Mapping
import re
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    Runnable,
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

from rag.config.settings import RagSettings, get_rag_settings
from rag.chains.context import FormattedContext, format_context
from rag.chains.models import RagResult, RagSource, RagStreamEvent
from rag.prompts import create_rag_prompt
from rag.retrievers.models import RetrievalResult


NO_CONTEXT_ANSWER = "知识库中没有足够信息回答这个问题。"


class RagChain(Runnable[Any, RagResult]):
    """Runnable wrapper around the Retriever → Prompt → LLM LCEL graph."""

    def __init__(
        self,
        retriever: Any,
        llm: Any,
        settings: RagSettings,
    ) -> None:
        if not callable(getattr(retriever, "invoke", None)):
            raise TypeError("retriever must provide an invoke() method.")
        if not callable(getattr(llm, "invoke", None)):
            raise TypeError("llm must provide an invoke() method.")
        if not isinstance(settings, RagSettings):
            raise TypeError("settings must be a RagSettings instance.")

        self.retriever = retriever
        self.llm = llm
        self.settings = settings
        self.prompt = create_rag_prompt()
        self._pipeline = self._build_pipeline()

    def invoke(
        self,
        input: str | Mapping[str, Any],
        config: Any | None = None,
        **kwargs: Any,
    ) -> RagResult:
        """Invoke the chain with a question string or ``{'question': ...}``."""

        return self._pipeline.invoke(input, config=config, **kwargs)

    def stream_answer(
        self,
        input: str | Mapping[str, Any],
    ) -> Iterator[RagStreamEvent]:
        """Retrieve once and forward native provider chunks as stream events."""

        normalized = _normalize_input(input)
        question = normalized["question"]
        retrieval_question = normalized["retrieval_question"]
        raw_documents = self.retriever.invoke(retrieval_question)
        prepared = self._prepare_state(
            {
                "question": question,
                "retrieval_question": retrieval_question,
                "contextualization_used": normalized[
                    "contextualization_used"
                ],
                "retrieved_documents": raw_documents,
            }
        )
        formatted_context = prepared["formatted_context"]
        if not formatted_context.used_documents:
            yield RagStreamEvent(
                type="done",
                result=self._build_refusal_result(prepared),
            )
            return

        stream = getattr(self.llm, "stream", None)
        if not callable(stream):
            raise TypeError("llm must provide native stream() support.")

        prompt_value = self.prompt.invoke(_prompt_inputs(prepared))
        chunks = stream(prompt_value)
        answer_parts: list[str] = []
        try:
            for chunk in chunks:
                content = _stream_chunk_text(chunk)
                if not content:
                    continue
                answer_parts.append(content)
                yield RagStreamEvent(type="token", content=content)
        finally:
            close = getattr(chunks, "close", None)
            if callable(close):
                close()

        result = self._build_answer_result(
            {
                "state": prepared,
                "answer": "".join(answer_parts),
            }
        )
        yield RagStreamEvent(type="done", result=result)

    def _build_pipeline(self) -> Runnable[Any, RagResult]:
        normalize_input = RunnableLambda(_normalize_input)
        retrieve = RunnableParallel(
            question=RunnableLambda(lambda value: value["question"]),
            retrieval_question=RunnableLambda(
                lambda value: value["retrieval_question"]
            ),
            contextualization_used=RunnableLambda(
                lambda value: value["contextualization_used"]
            ),
            retrieved_documents=(
                RunnableLambda(lambda value: value["retrieval_question"])
                | self.retriever
            ),
        )
        prepare = RunnableLambda(self._prepare_state)
        answer_branch = (
            RunnableParallel(
                state=RunnablePassthrough(),
                answer=(
                    RunnableLambda(_prompt_inputs)
                    | self.prompt
                    | self.llm
                    | StrOutputParser()
                ),
            )
            | RunnableLambda(self._build_answer_result)
        )
        refusal_branch = RunnableLambda(self._build_refusal_result)
        branch = RunnableBranch(
            (
                lambda state: not state["formatted_context"].used_documents,
                refusal_branch,
            ),
            answer_branch,
        )
        return normalize_input | retrieve | prepare | branch

    def _prepare_state(self, state: dict[str, Any]) -> dict[str, Any]:
        raw_documents = state["retrieved_documents"]
        documents, score_by_document_id = _coerce_retrieval_output(raw_documents)
        formatted_context = format_context(
            documents,
            settings=self.settings,
        )
        return {
            "question": state["question"],
            "retrieval_question": state["retrieval_question"],
            "contextualization_used": state["contextualization_used"],
            "retrieved_documents": documents,
            "score_by_document_id": score_by_document_id,
            "formatted_context": formatted_context,
        }

    def _build_answer_result(self, state: dict[str, Any]) -> RagResult:
        prepared = state["state"]
        answer = state["answer"]
        formatted_context = prepared["formatted_context"]
        used_documents = formatted_context.used_documents
        scores = prepared["score_by_document_id"]
        sources = [
            _build_source(document, index=index, score=scores.get(id(document)))
            for index, document in enumerate(used_documents, start=1)
        ]
        valid_source_ids = {source.source_id for source in sources}
        return RagResult(
            question=prepared["question"],
            answer=_remove_invalid_citations(str(answer), valid_source_ids),
            sources=sources,
            retrieved_documents=prepared["retrieved_documents"],
            used_documents=used_documents,
            retrieval_count=len(prepared["retrieved_documents"]),
            refused_due_to_no_context=False,
            retrieval_question=prepared["retrieval_question"],
            contextualization_used=prepared["contextualization_used"],
        )

    @staticmethod
    def _build_refusal_result(state: dict[str, Any]) -> RagResult:
        return RagResult(
            question=state["question"],
            answer=NO_CONTEXT_ANSWER,
            sources=[],
            retrieved_documents=state["retrieved_documents"],
            used_documents=[],
            retrieval_count=len(state["retrieved_documents"]),
            refused_due_to_no_context=True,
            retrieval_question=state["retrieval_question"],
            contextualization_used=state["contextualization_used"],
        )


def create_rag_chain(
    retriever: Any,
    llm: Any,
    settings: RagSettings | None = None,
) -> RagChain:
    """Create an LCEL RAG Chain using injected Retriever and LLM resources."""

    resolved_settings = settings or get_rag_settings()
    return RagChain(
        retriever=retriever,
        llm=llm,
        settings=resolved_settings,
    )


def _normalize_input(value: object) -> dict[str, Any]:
    if isinstance(value, str):
        question = value
        retrieval_question = value
        contextualization_used = False
    elif isinstance(value, Mapping):
        question = value.get("question")
        retrieval_question = value.get("retrieval_question", question)
        contextualization_used = value.get("contextualization_used", False)
    else:
        question = None
        retrieval_question = None
        contextualization_used = False
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if (
        not isinstance(retrieval_question, str)
        or not retrieval_question.strip()
    ):
        raise ValueError("retrieval_question must be a non-empty string.")
    if not isinstance(contextualization_used, bool):
        raise ValueError("contextualization_used must be a boolean.")
    return {
        "question": question,
        "retrieval_question": retrieval_question,
        "contextualization_used": contextualization_used,
    }


def _prompt_inputs(state: dict[str, Any]) -> dict[str, str]:
    formatted_context: FormattedContext = state["formatted_context"]
    return {
        "question": state["question"],
        "context": formatted_context.text,
    }


def _coerce_retrieval_output(
    raw_documents: object,
) -> tuple[list[Document], dict[int, float]]:
    if isinstance(raw_documents, RetrievalResult):
        documents = [item.document for item in raw_documents.items]
        scores = {id(item.document): item.score for item in raw_documents.items}
        return documents, scores
    if not isinstance(raw_documents, list):
        raise TypeError("retriever must return list[Document] or RetrievalResult.")
    if not all(isinstance(document, Document) for document in raw_documents):
        raise TypeError("retriever returned a value that is not a Document.")
    return list(raw_documents), {}


def _build_source(
    document: Document,
    *,
    index: int,
    score: float | None,
) -> RagSource:
    metadata = document.metadata
    return RagSource(
        source_id=f"S{index}",
        source=(
            str(metadata["source"])
            if metadata.get("source") is not None
            else None
        ),
        document_key=(
            str(metadata["document_key"])
            if metadata.get("document_key") is not None
            else None
        ),
        page=_optional_int(metadata.get("page")),
        chunk_index=_optional_int(metadata.get("chunk_index")),
        start_index=_optional_int(metadata.get("start_index")),
        score=score,
    )


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _remove_invalid_citations(answer: str, valid_source_ids: set[str]) -> str:
    """Remove nonexistent ``[S<number>]`` citations without another LLM call."""

    def replace(match: re.Match[str]) -> str:
        source_id = f"S{match.group(1)}"
        return match.group(0) if source_id in valid_source_ids else ""

    return re.sub(r"\[S(\d+)\]", replace, answer)


def _stream_chunk_text(chunk: object) -> str:
    if isinstance(chunk, str):
        return chunk
    content = getattr(chunk, "content", None)
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    raise TypeError("LLM stream returned a chunk with unsupported content.")


__all__ = [
    "NO_CONTEXT_ANSWER",
    "RagChain",
    "create_rag_chain",
]
