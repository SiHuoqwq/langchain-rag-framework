"""Score-aware Chroma retrieval with explicit cosine-distance semantics."""

from copy import deepcopy
import math
from typing import Any

from chromadb.api.types import validate_where

from rag.retrievers.models import RetrievalResult, RetrievedDocument
from rag.vectorstores.chroma_store import ChromaStore


COSINE_DISTANCE_SCORE_TYPE = "cosine_distance"


def search_with_scores(
    vector_store: Any,
    query: str,
    *,
    top_k: int = 4,
    max_distance: float | None = None,
    metadata_filter: dict[str, Any] | None = None,
) -> RetrievalResult:
    """Return ranked results using an optional maximum cosine distance.

    This API intentionally exposes ``max_distance`` rather than the ambiguous
    ``score_threshold`` name. Chroma returns raw cosine distances here, and a
    result is retained when ``distance <= max_distance``.
    """

    validate_query(query)
    validate_top_k(top_k)
    normalized_max_distance = validate_max_distance(max_distance)
    normalized_filter = normalize_metadata_filter(metadata_filter)
    langchain_store = unwrap_vector_store(vector_store)
    _require_cosine_distance_collection(langchain_store)

    raw_results = langchain_store.similarity_search_with_score(
        query,
        k=top_k,
        filter=normalized_filter,
    )
    scored_documents = [
        (document, _validate_distance_score(score, result_index=index))
        for index, (document, score) in enumerate(raw_results)
    ]
    scored_documents.sort(key=lambda item: item[1])
    if normalized_max_distance is not None:
        scored_documents = [
            item
            for item in scored_documents
            if item[1] <= normalized_max_distance
        ]

    items = [
        RetrievedDocument.from_document(
            document,
            score=score,
            rank=rank,
        )
        for rank, (document, score) in enumerate(scored_documents, start=1)
    ]
    return RetrievalResult(
        query=query,
        items=items,
        requested_k=top_k,
        returned_count=len(items),
        score_type=COSINE_DISTANCE_SCORE_TYPE,
    )


def unwrap_vector_store(vector_store: Any) -> Any:
    """Return the injected LangChain VectorStore without creating resources."""

    if isinstance(vector_store, ChromaStore):
        return vector_store.vectorstore
    if vector_store is None:
        raise TypeError("vector_store must be provided by Dependency Injection.")
    if not callable(getattr(vector_store, "similarity_search", None)):
        raise TypeError("vector_store must implement LangChain search methods.")
    return vector_store


def normalize_metadata_filter(
    metadata_filter: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Validate against ChromaDB 0.5.23's Where grammar and deep-copy it."""

    if metadata_filter is None:
        return None
    try:
        validate_where(metadata_filter)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Chroma metadata_filter: {exc}") from exc
    return deepcopy(metadata_filter)


def validate_query(query: object) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    return query


def validate_top_k(top_k: object) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    return top_k


def validate_max_distance(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("max_distance must be a cosine distance in [0, 2].")
    normalized = float(value)
    if not math.isfinite(normalized) or not 0 <= normalized <= 2:
        raise ValueError("max_distance must be a cosine distance in [0, 2].")
    return normalized


def _require_cosine_distance_collection(vector_store: Any) -> None:
    collection = getattr(vector_store, "_collection", None)
    metadata = getattr(collection, "metadata", None) or {}
    distance_function = metadata.get("hnsw:space")
    if distance_function != "cosine":
        raise ValueError(
            "search_with_scores requires a Chroma Collection configured with "
            f"hnsw:space='cosine'; current={distance_function!r}."
        )


def _validate_distance_score(score: object, *, result_index: int) -> float:
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise TypeError(
            f"Chroma result {result_index} returned a non-numeric distance."
        )
    normalized = float(score)
    if not math.isfinite(normalized):
        raise ValueError(
            f"Chroma result {result_index} returned NaN or Infinity distance."
        )
    return normalized
