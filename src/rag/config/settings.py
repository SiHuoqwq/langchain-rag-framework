"""Application configuration loaded from environment variables."""

from functools import lru_cache
import math
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# 项目根目录固定由当前文件位置推导，避免依赖启动命令所在目录。
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = PROJECT_ROOT / ".env"

# 先加载本地 .env；override=False 确保操作系统环境变量具有更高优先级。
load_dotenv(dotenv_path=ENV_FILE, override=False)


DEFAULT_TEXT_SPLITTER_CHUNK_SIZE = 450
DEFAULT_TEXT_SPLITTER_CHUNK_OVERLAP = 80
DEFAULT_CHROMA_PERSIST_DIRECTORY = Path("data/chroma")
DEFAULT_CHROMA_COLLECTION_NAME = "rag_documents"
DEFAULT_CHROMA_DISTANCE_FUNCTION = "cosine"
DEFAULT_RETRIEVER_SEARCH_TYPE = "similarity"
DEFAULT_RETRIEVER_TOP_K = 4
DEFAULT_RETRIEVER_FETCH_K = 20
DEFAULT_RETRIEVER_MMR_LAMBDA_MULT = 0.5
DEFAULT_RAG_MAX_CONTEXT_CHARS = 12000
DEFAULT_CHAT_HISTORY_MAX_MESSAGES = 6
DEFAULT_CHAT_HISTORY_MAX_CHARS = 6000
DEFAULT_CHAT_HISTORY_CONTEXTUALIZATION_ENABLED = True
DEFAULT_MAX_UPLOAD_SIZE_MB = 20
DEFAULT_API_CORS_ORIGINS = "http://localhost:5173"


def resolve_chroma_persist_directory(value: str | Path) -> Path:
    """Resolve Chroma persistence paths relative to the project root."""

    if isinstance(value, str):
        normalized = value.strip()
        if not normalized:
            raise ValueError("CHROMA_PERSIST_DIRECTORY must not be empty.")
        path = Path(normalized)
    elif isinstance(value, Path):
        path = value
    else:
        raise ValueError("CHROMA_PERSIST_DIRECTORY must be a path string or Path.")

    path = path.expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


class ChromaSettings(BaseSettings):
    """Validated configuration for the embedded persistent Chroma client."""

    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    chroma_persist_directory: Path = Field(
        default_factory=lambda: resolve_chroma_persist_directory(
            DEFAULT_CHROMA_PERSIST_DIRECTORY
        ),
        validation_alias="CHROMA_PERSIST_DIRECTORY",
    )
    chroma_collection_name: str = Field(
        default=DEFAULT_CHROMA_COLLECTION_NAME,
        validation_alias="CHROMA_COLLECTION_NAME",
    )
    chroma_distance_function: str = Field(
        default=DEFAULT_CHROMA_DISTANCE_FUNCTION,
        validation_alias="CHROMA_DISTANCE_FUNCTION",
    )

    @field_validator("chroma_persist_directory", mode="before")
    @classmethod
    def validate_chroma_persist_directory(cls, value: object) -> Path:
        if not isinstance(value, (str, Path)):
            raise ValueError(
                "CHROMA_PERSIST_DIRECTORY must be a path string or Path."
            )
        return resolve_chroma_persist_directory(value)

    @field_validator("chroma_collection_name", mode="before")
    @classmethod
    def validate_chroma_collection_name(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("CHROMA_COLLECTION_NAME must be a string.")
        normalized = value.strip()
        if not normalized:
            raise ValueError("CHROMA_COLLECTION_NAME must not be empty.")
        return normalized

    @field_validator("chroma_distance_function", mode="before")
    @classmethod
    def validate_chroma_distance_function(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("CHROMA_DISTANCE_FUNCTION must be a string.")
        normalized = value.strip().lower()
        if normalized != DEFAULT_CHROMA_DISTANCE_FUNCTION:
            raise ValueError(
                "CHROMA_DISTANCE_FUNCTION currently supports only 'cosine'."
            )
        return normalized


class TextSplitterSettings(BaseSettings):
    """Validated configuration for character-based document splitting."""

    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    text_splitter_chunk_size: int = Field(
        default=DEFAULT_TEXT_SPLITTER_CHUNK_SIZE,
        validation_alias="TEXT_SPLITTER_CHUNK_SIZE",
    )
    text_splitter_chunk_overlap: int = Field(
        default=DEFAULT_TEXT_SPLITTER_CHUNK_OVERLAP,
        validation_alias="TEXT_SPLITTER_CHUNK_OVERLAP",
    )

    @field_validator(
        "text_splitter_chunk_size",
        "text_splitter_chunk_overlap",
        mode="before",
    )
    @classmethod
    def validate_splitter_integer(cls, value: object) -> int:
        if isinstance(value, bool):
            raise ValueError("Text Splitter size values must be integers.")
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped.isdigit():
                raise ValueError("Text Splitter size values must be integers.")
            value = int(stripped)
        if not isinstance(value, int):
            raise ValueError("Text Splitter size values must be integers.")
        return value

    @model_validator(mode="after")
    def validate_splitter_relationship(self) -> "TextSplitterSettings":
        if self.text_splitter_chunk_size <= 0:
            raise ValueError("TEXT_SPLITTER_CHUNK_SIZE must be greater than zero.")
        if self.text_splitter_chunk_overlap < 0:
            raise ValueError("TEXT_SPLITTER_CHUNK_OVERLAP must not be negative.")
        if self.text_splitter_chunk_overlap >= self.text_splitter_chunk_size:
            raise ValueError(
                "TEXT_SPLITTER_CHUNK_OVERLAP must be smaller than "
                "TEXT_SPLITTER_CHUNK_SIZE."
            )
        return self


class EmbeddingSettings(BaseSettings):
    """Validated settings for the configured Embedding provider."""

    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    embedding_provider: str = Field(
        default="huggingface",
        validation_alias="EMBEDDING_PROVIDER",
    )
    embedding_model_name: str = Field(
        default="BAAI/bge-small-zh-v1.5",
        validation_alias="EMBEDDING_MODEL_NAME",
    )
    embedding_device: str = Field(
        default="cpu",
        validation_alias="EMBEDDING_DEVICE",
    )
    embedding_normalize: bool = Field(
        default=True,
        validation_alias="EMBEDDING_NORMALIZE",
    )
    embedding_batch_size: int = Field(
        default=16,
        validation_alias="EMBEDDING_BATCH_SIZE",
    )
    embedding_cache_folder: str | None = Field(
        default=None,
        validation_alias="EMBEDDING_CACHE_FOLDER",
    )

    @field_validator(
        "embedding_provider",
        "embedding_model_name",
        "embedding_device",
        mode="before",
    )
    @classmethod
    def validate_required_text(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("Embedding text configuration values must be strings.")
        normalized = value.strip()
        if not normalized:
            raise ValueError("Embedding text configuration values must not be empty.")
        return normalized

    @field_validator("embedding_batch_size", mode="before")
    @classmethod
    def validate_embedding_batch_size(cls, value: object) -> int:
        if isinstance(value, bool):
            raise ValueError("EMBEDDING_BATCH_SIZE must be a positive integer.")
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped.isdigit():
                raise ValueError("EMBEDDING_BATCH_SIZE must be a positive integer.")
            value = int(stripped)
        if not isinstance(value, int):
            raise ValueError("EMBEDDING_BATCH_SIZE must be a positive integer.")
        if value <= 0:
            raise ValueError("EMBEDDING_BATCH_SIZE must be greater than zero.")
        return value

    @field_validator("embedding_cache_folder", mode="before")
    @classmethod
    def normalize_embedding_cache_folder(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("EMBEDDING_CACHE_FOLDER must be a path string or empty.")
        normalized = value.strip()
        return normalized or None


class VectorStoreSettings(EmbeddingSettings, ChromaSettings):
    """Embedding and Chroma settings required by the VectorStore layer."""


class RetrieverSettings(BaseSettings):
    """Validated configuration for similarity and MMR retrieval."""

    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    retriever_search_type: str = Field(
        default=DEFAULT_RETRIEVER_SEARCH_TYPE,
        validation_alias="RETRIEVER_SEARCH_TYPE",
    )
    retriever_top_k: int = Field(
        default=DEFAULT_RETRIEVER_TOP_K,
        validation_alias="RETRIEVER_TOP_K",
    )
    retriever_fetch_k: int = Field(
        default=DEFAULT_RETRIEVER_FETCH_K,
        validation_alias="RETRIEVER_FETCH_K",
    )
    retriever_mmr_lambda_mult: float = Field(
        default=DEFAULT_RETRIEVER_MMR_LAMBDA_MULT,
        validation_alias="RETRIEVER_MMR_LAMBDA_MULT",
    )
    retriever_max_distance: float | None = Field(
        default=None,
        validation_alias="RETRIEVER_MAX_DISTANCE",
    )

    @field_validator("retriever_search_type", mode="before")
    @classmethod
    def validate_retriever_search_type(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("RETRIEVER_SEARCH_TYPE must be a string.")
        normalized = value.strip().lower()
        if normalized not in {"similarity", "mmr"}:
            raise ValueError(
                "RETRIEVER_SEARCH_TYPE must be 'similarity' or 'mmr'."
            )
        return normalized

    @field_validator("retriever_top_k", "retriever_fetch_k", mode="before")
    @classmethod
    def validate_retriever_positive_integer(cls, value: object) -> int:
        if isinstance(value, bool):
            raise ValueError("Retriever top_k and fetch_k must be positive integers.")
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped.isdigit():
                raise ValueError(
                    "Retriever top_k and fetch_k must be positive integers."
                )
            value = int(stripped)
        if not isinstance(value, int) or value <= 0:
            raise ValueError("Retriever top_k and fetch_k must be positive integers.")
        return value

    @field_validator("retriever_mmr_lambda_mult", mode="before")
    @classmethod
    def validate_retriever_lambda_mult(cls, value: object) -> float:
        if isinstance(value, bool):
            raise ValueError("RETRIEVER_MMR_LAMBDA_MULT must be between 0 and 1.")
        if isinstance(value, str):
            try:
                value = float(value.strip())
            except ValueError as exc:
                raise ValueError(
                    "RETRIEVER_MMR_LAMBDA_MULT must be between 0 and 1."
                ) from exc
        if not isinstance(value, (int, float)):
            raise ValueError("RETRIEVER_MMR_LAMBDA_MULT must be between 0 and 1.")
        normalized = float(value)
        if not math.isfinite(normalized) or not 0 <= normalized <= 1:
            raise ValueError("RETRIEVER_MMR_LAMBDA_MULT must be between 0 and 1.")
        return normalized

    @field_validator("retriever_max_distance", mode="before")
    @classmethod
    def validate_retriever_max_distance(
        cls,
        value: object,
    ) -> float | None:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if isinstance(value, bool):
            raise ValueError(
                "RETRIEVER_MAX_DISTANCE must be a cosine distance in [0, 2]."
            )
        if isinstance(value, str):
            try:
                value = float(value.strip())
            except ValueError as exc:
                raise ValueError(
                    "RETRIEVER_MAX_DISTANCE must be a cosine distance in [0, 2]."
                ) from exc
        if not isinstance(value, (int, float)):
            raise ValueError(
                "RETRIEVER_MAX_DISTANCE must be a cosine distance in [0, 2]."
            )
        normalized = float(value)
        if not math.isfinite(normalized) or not 0 <= normalized <= 2:
            raise ValueError(
                "RETRIEVER_MAX_DISTANCE must be a cosine distance in [0, 2]."
            )
        return normalized

    @model_validator(mode="after")
    def validate_retriever_relationships(self) -> "RetrieverSettings":
        if (
            self.retriever_search_type == "mmr"
            and self.retriever_fetch_k < self.retriever_top_k
        ):
            raise ValueError(
                "RETRIEVER_FETCH_K must be greater than or equal to "
                "RETRIEVER_TOP_K when RETRIEVER_SEARCH_TYPE='mmr'."
            )
        if (
            self.retriever_search_type == "mmr"
            and self.retriever_max_distance is not None
        ):
            raise ValueError(
                "RETRIEVER_MAX_DISTANCE is not supported for MMR because "
                "langchain-chroma does not return a reliable MMR distance."
            )
        return self


class RagSettings(BaseSettings):
    """Validated settings for the LCEL RAG Chain."""

    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    rag_max_context_chars: int = Field(
        default=DEFAULT_RAG_MAX_CONTEXT_CHARS,
        validation_alias="RAG_MAX_CONTEXT_CHARS",
    )
    chat_history_max_messages: int = Field(
        default=DEFAULT_CHAT_HISTORY_MAX_MESSAGES,
        ge=1,
        le=DEFAULT_CHAT_HISTORY_MAX_MESSAGES,
        validation_alias="CHAT_HISTORY_MAX_MESSAGES",
    )
    chat_history_max_chars: int = Field(
        default=DEFAULT_CHAT_HISTORY_MAX_CHARS,
        ge=1,
        le=DEFAULT_CHAT_HISTORY_MAX_CHARS,
        validation_alias="CHAT_HISTORY_MAX_CHARS",
    )
    chat_history_contextualization_enabled: bool = Field(
        default=DEFAULT_CHAT_HISTORY_CONTEXTUALIZATION_ENABLED,
        validation_alias="CHAT_HISTORY_CONTEXTUALIZATION_ENABLED",
    )

    @field_validator("rag_max_context_chars", mode="before")
    @classmethod
    def validate_rag_max_context_chars(cls, value: object) -> int:
        if isinstance(value, bool):
            raise ValueError("RAG_MAX_CONTEXT_CHARS must be a positive integer.")
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped.isdigit():
                raise ValueError("RAG_MAX_CONTEXT_CHARS must be a positive integer.")
            value = int(stripped)
        if not isinstance(value, int) or value <= 0:
            raise ValueError("RAG_MAX_CONTEXT_CHARS must be a positive integer.")
        return value


class UiSettings(BaseSettings):
    """Validated settings for the local Streamlit upload boundary."""

    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    max_upload_size_mb: int = Field(
        default=DEFAULT_MAX_UPLOAD_SIZE_MB,
        validation_alias="MAX_UPLOAD_SIZE_MB",
    )

    @field_validator("max_upload_size_mb", mode="before")
    @classmethod
    def validate_max_upload_size_mb(cls, value: object) -> int:
        if isinstance(value, bool):
            raise ValueError("MAX_UPLOAD_SIZE_MB must be a positive integer.")
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped.isdigit():
                raise ValueError("MAX_UPLOAD_SIZE_MB must be a positive integer.")
            value = int(stripped)
        if not isinstance(value, int) or value <= 0:
            raise ValueError("MAX_UPLOAD_SIZE_MB must be a positive integer.")
        return value


class ApiSettings(BaseSettings):
    """Validated configuration for the FastAPI HTTP boundary."""

    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    api_cors_origins: str = Field(
        default=DEFAULT_API_CORS_ORIGINS,
        validation_alias="API_CORS_ORIGINS",
    )
    api_cors_allow_credentials: bool = Field(
        default=True,
        validation_alias="API_CORS_ALLOW_CREDENTIALS",
    )

    @field_validator("api_cors_origins", mode="before")
    @classmethod
    def validate_api_cors_origins(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("API_CORS_ORIGINS must be a comma-separated string.")
        origins = [item.strip().rstrip("/") for item in value.split(",")]
        origins = [item for item in origins if item]
        if not origins:
            raise ValueError("API_CORS_ORIGINS must contain at least one origin.")
        for origin in origins:
            if origin != "*" and not origin.startswith(("http://", "https://")):
                raise ValueError(
                    "API_CORS_ORIGINS entries must be HTTP(S) origins."
                )
        return ",".join(dict.fromkeys(origins))

    @model_validator(mode="after")
    def validate_cors_credentials(self) -> "ApiSettings":
        if (
            self.api_cors_allow_credentials
            and "*" in self.cors_origins
        ):
            raise ValueError(
                "API_CORS_ORIGINS cannot contain '*' when credentials are enabled."
            )
        return self

    @property
    def cors_origins(self) -> tuple[str, ...]:
        return tuple(self.api_cors_origins.split(","))


class Settings(
    VectorStoreSettings,
    TextSplitterSettings,
    RetrieverSettings,
    RagSettings,
    UiSettings,
    ApiSettings,
):
    """Validated application settings for external services."""

    # SecretStr 会在 repr 和日志输出中隐藏 API Key（接口密钥）的明文。
    deepseek_api_key: SecretStr = Field(
        ...,
        min_length=1,
        validation_alias="DEEPSEEK_API_KEY",
    )
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com",
        min_length=1,
        validation_alias="DEEPSEEK_BASE_URL",
    )
    deepseek_model: str = Field(
        default="deepseek-v4-pro",
        min_length=1,
        validation_alias="DEEPSEEK_MODEL",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return one cached Settings instance for the current process."""

    return Settings()


@lru_cache(maxsize=1)
def get_embedding_settings() -> EmbeddingSettings:
    """Return cached Embedding-only settings without requiring an LLM API key."""

    return EmbeddingSettings()


@lru_cache(maxsize=1)
def get_text_splitter_settings() -> TextSplitterSettings:
    """Return cached Text Splitter settings for the current process."""

    return TextSplitterSettings()


@lru_cache(maxsize=1)
def get_vector_store_settings() -> VectorStoreSettings:
    """Return cached Chroma and Embedding settings without requiring an API key."""

    return VectorStoreSettings()


@lru_cache(maxsize=1)
def get_retriever_settings() -> RetrieverSettings:
    """Return cached Retriever settings for the current process."""

    return RetrieverSettings()


@lru_cache(maxsize=1)
def get_rag_settings() -> RagSettings:
    """Return cached RAG Chain settings without requiring an API key."""

    return RagSettings()


@lru_cache(maxsize=1)
def get_ui_settings() -> UiSettings:
    """Return cached Streamlit settings without requiring an API key."""

    return UiSettings()


@lru_cache(maxsize=1)
def get_api_settings() -> ApiSettings:
    """Return cached API-only settings without requiring an LLM API key."""

    return ApiSettings()
