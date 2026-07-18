"""Runnable Retriever creation and score-aware Chroma search."""

from rag.retrievers.factory import ConfiguredRetriever, create_retriever
from rag.retrievers.models import RetrievalResult, RetrievedDocument
from rag.retrievers.search import (
    COSINE_DISTANCE_SCORE_TYPE,
    normalize_metadata_filter,
    search_with_scores,
)

__all__ = [
    "COSINE_DISTANCE_SCORE_TYPE",
    "ConfiguredRetriever",
    "RetrievalResult",
    "RetrievedDocument",
    "create_retriever",
    "normalize_metadata_filter",
    "search_with_scores",
]
