"""Configurable Embedding model creation and diagnostics."""

from rag.embeddings.factory import (
    EmbeddingInputLength,
    create_embedding_model,
    get_embedding_max_token_length,
    inspect_embedding_input_lengths,
)
from rag.embeddings.validation import (
    EmbeddingInputTooLongError,
    EmbeddingInputValidationResult,
    OversizedEmbeddingDocument,
    validate_embedding_inputs,
)

__all__ = [
    "EmbeddingInputLength",
    "EmbeddingInputTooLongError",
    "EmbeddingInputValidationResult",
    "OversizedEmbeddingDocument",
    "create_embedding_model",
    "get_embedding_max_token_length",
    "inspect_embedding_input_lengths",
    "validate_embedding_inputs",
]
