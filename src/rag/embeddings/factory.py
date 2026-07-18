"""Lazy factory and explicit input-length diagnostics for Embedding models."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from rag.config.settings import (
    EmbeddingSettings,
    get_embedding_settings,
)


SUPPORTED_EMBEDDING_PROVIDER = "huggingface"


@dataclass(frozen=True, slots=True)
class EmbeddingInputLength:
    """Tokenizer length diagnostics without retaining the inspected text."""

    text_index: int
    character_length: int
    token_length: int
    max_seq_length: int
    may_be_truncated: bool


def create_embedding_model(
    settings: EmbeddingSettings | None = None,
) -> Embeddings:
    """Create the configured LangChain Embeddings implementation lazily."""

    embedding_settings = settings or get_embedding_settings()
    provider = embedding_settings.embedding_provider.lower()

    if provider != SUPPORTED_EMBEDDING_PROVIDER:
        raise ValueError(
            f"Unsupported embedding provider '{embedding_settings.embedding_provider}'. "
            f"Supported providers: {SUPPORTED_EMBEDDING_PROVIDER}."
        )

    constructor_kwargs: dict[str, Any] = {
        "model_name": embedding_settings.embedding_model_name,
        "model_kwargs": {"device": embedding_settings.embedding_device},
        "encode_kwargs": {
            "normalize_embeddings": embedding_settings.embedding_normalize,
            "batch_size": embedding_settings.embedding_batch_size,
        },
    }
    if embedding_settings.embedding_cache_folder is not None:
        constructor_kwargs["cache_folder"] = (
            embedding_settings.embedding_cache_folder
        )

    # Sentence Transformer 的下载和加载只发生在工厂函数被调用时。
    return HuggingFaceEmbeddings(**constructor_kwargs)


def inspect_embedding_input_lengths(
    texts: Sequence[str],
    embedding_model: Embeddings,
) -> list[EmbeddingInputLength]:
    """Measure untruncated Token lengths using the loaded model's Tokenizer.

    This diagnostic is opt-in and is never called by ``embed_documents`` or
    ``embed_query``, so normal Embedding calls do not pay repeated tokenization
    overhead.
    """

    tokenizer, max_seq_length = _get_tokenizer_context(embedding_model)

    reports: list[EmbeddingInputLength] = []
    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise TypeError(f"texts[{index}] must be a string.")
        encoded = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
        )
        input_ids = encoded.get("input_ids")
        if not isinstance(input_ids, list):
            raise TypeError("Tokenizer did not return input_ids as a list.")
        token_length = len(input_ids)
        reports.append(
            EmbeddingInputLength(
                text_index=index,
                character_length=len(text),
                token_length=token_length,
                max_seq_length=max_seq_length,
                may_be_truncated=token_length > max_seq_length,
            )
        )

    return reports


def get_embedding_max_token_length(embedding_model: Embeddings) -> int:
    """Return the loaded model's validated maximum Token input length."""

    _, max_seq_length = _get_tokenizer_context(embedding_model)
    return max_seq_length


def _get_tokenizer_context(embedding_model: Embeddings) -> tuple[Any, int]:
    client = _get_sentence_transformer_client(embedding_model)
    tokenizer = getattr(client, "tokenizer", None)
    max_seq_length = getattr(client, "max_seq_length", None)

    if tokenizer is None or not callable(tokenizer):
        raise TypeError("Embedding model does not expose a callable Tokenizer.")
    if (
        isinstance(max_seq_length, bool)
        or not isinstance(max_seq_length, int)
        or max_seq_length <= 0
    ):
        raise ValueError("Embedding model does not expose a valid max_seq_length.")
    return tokenizer, max_seq_length


def _get_sentence_transformer_client(embedding_model: Embeddings) -> Any:
    client = getattr(embedding_model, "client", None)
    if client is None:
        # 兼容未来可能使用私有属性名的 LangChain Hugging Face 版本。
        client = getattr(embedding_model, "_client", None)
    if client is None:
        raise TypeError(
            "Input-length diagnostics require a loaded HuggingFaceEmbeddings model."
        )
    return client
