"""Factory for standard LangChain similarity and MMR Retrievers."""

import math
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

from rag.config.settings import RetrieverSettings, get_retriever_settings
from rag.retrievers.search import (
    normalize_metadata_filter,
    search_with_scores,
    unwrap_vector_store,
    validate_query,
    validate_max_distance,
    validate_top_k,
)


SUPPORTED_SEARCH_TYPES = ("similarity", "mmr")


class ConfiguredRetriever(BaseRetriever):
    """Runnable Retriever that validates queries and preserves Documents."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_store: Any = Field(exclude=True)
    search_type: str
    search_kwargs: dict[str, Any]
    max_distance: float | None = None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        del run_manager
        validate_query(query)

        if self.search_type == "similarity":
            if self.max_distance is not None:
                result = search_with_scores(
                    self.vector_store,
                    query,
                    top_k=self.search_kwargs["k"],
                    max_distance=self.max_distance,
                    metadata_filter=self.search_kwargs.get("filter"),
                )
                return [item.document for item in result.items]
            return self.vector_store.similarity_search(
                query,
                **self.search_kwargs,
            )

        if self.search_type == "mmr":
            return self.vector_store.max_marginal_relevance_search(
                query,
                **self.search_kwargs,
            )

        raise ValueError(f"Unsupported Retriever search_type: {self.search_type!r}.")


def create_retriever(
    vector_store: Any,
    settings: RetrieverSettings | None = None,
    *,
    search_type: str | None = None,
    top_k: int | None = None,
    fetch_k: int | None = None,
    lambda_mult: float | None = None,
    max_distance: float | None = None,
    metadata_filter: dict[str, Any] | None = None,
) -> BaseRetriever:
    """Create a Runnable Retriever using only injected VectorStore resources."""

    if settings is not None and not isinstance(settings, RetrieverSettings):
        raise TypeError("settings must be a RetrieverSettings instance.")
    resolved_settings = settings or get_retriever_settings()
    resolved_search_type = _validate_search_type(
        resolved_settings.retriever_search_type
        if search_type is None
        else search_type
    )
    resolved_top_k = validate_top_k(
        resolved_settings.retriever_top_k if top_k is None else top_k
    )
    resolved_fetch_k = _validate_positive_integer(
        "fetch_k",
        resolved_settings.retriever_fetch_k if fetch_k is None else fetch_k,
    )
    resolved_lambda_mult = _validate_lambda_mult(
        resolved_settings.retriever_mmr_lambda_mult
        if lambda_mult is None
        else lambda_mult
    )
    resolved_max_distance = validate_max_distance(
        resolved_settings.retriever_max_distance
        if max_distance is None
        else max_distance
    )
    normalized_filter = normalize_metadata_filter(metadata_filter)
    langchain_store = unwrap_vector_store(vector_store)

    search_kwargs: dict[str, Any] = {"k": resolved_top_k}
    if normalized_filter is not None:
        search_kwargs["filter"] = normalized_filter

    if resolved_search_type == "mmr":
        if resolved_fetch_k < resolved_top_k:
            raise ValueError("fetch_k must be greater than or equal to top_k for MMR.")
        if resolved_max_distance is not None:
            raise ValueError(
                "max_distance is not supported for MMR because "
                "langchain-chroma does not return a reliable MMR distance."
            )
        if not callable(
            getattr(langchain_store, "max_marginal_relevance_search", None)
        ):
            raise TypeError("vector_store does not support MMR search.")
        search_kwargs.update(
            {
                "fetch_k": resolved_fetch_k,
                "lambda_mult": resolved_lambda_mult,
            }
        )

    return ConfiguredRetriever(
        vector_store=langchain_store,
        search_type=resolved_search_type,
        search_kwargs=search_kwargs,
        max_distance=resolved_max_distance,
    )


def _validate_search_type(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("search_type must be 'similarity' or 'mmr'.")
    normalized = value.strip().lower()
    if normalized not in SUPPORTED_SEARCH_TYPES:
        raise ValueError("search_type must be 'similarity' or 'mmr'.")
    return normalized


def _validate_positive_integer(field_name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")
    return value


def _validate_lambda_mult(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("lambda_mult must be between 0 and 1.")
    normalized = float(value)
    if not math.isfinite(normalized) or not 0 <= normalized <= 1:
        raise ValueError("lambda_mult must be between 0 and 1.")
    return normalized
