"""Factory and convenience function for recursive document splitting."""

from copy import deepcopy

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config.settings import (
    DEFAULT_TEXT_SPLITTER_CHUNK_OVERLAP,
    DEFAULT_TEXT_SPLITTER_CHUNK_SIZE,
    TextSplitterSettings,
    get_text_splitter_settings,
)


# Backward-compatible names derived from the centralized configuration defaults.
DEFAULT_CHUNK_SIZE = DEFAULT_TEXT_SPLITTER_CHUNK_SIZE
DEFAULT_CHUNK_OVERLAP = DEFAULT_TEXT_SPLITTER_CHUNK_OVERLAP
DEFAULT_SEPARATORS = (
    "\n\n",
    "\n",
    r"[。！？；]",
    r"[.!?]\s+",
    " ",
    "",
)


def create_text_splitter(
    *,
    settings: TextSplitterSettings | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> RecursiveCharacterTextSplitter:
    """Create the default recursive character-based text splitter."""

    resolved_chunk_size, resolved_chunk_overlap = _resolve_chunk_config(
        settings=settings,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    _validate_chunk_config(
        chunk_size=resolved_chunk_size,
        chunk_overlap=resolved_chunk_overlap,
    )

    return RecursiveCharacterTextSplitter(
        separators=list(DEFAULT_SEPARATORS),
        chunk_size=resolved_chunk_size,
        chunk_overlap=resolved_chunk_overlap,
        # 句末标点应保留在它终止的句子中；空行和换行仍具有最高优先级。
        keep_separator="end",
        # 中英文句末标点分别作为同一级边界，避免某一种标点抢占递归层级。
        is_separator_regex=True,
        # 当前大小按 Python 字符数计算，不依赖特定模型的 Tokenizer（分词器）。
        length_function=len,
        add_start_index=True,
    )


def split_documents(
    documents: list[Document],
    *,
    settings: TextSplitterSettings | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split Documents and attach per-source Chunk traceability metadata."""

    splitter = create_text_splitter(
        settings=settings,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[Document] = []
    for document in documents:
        source_chunks = splitter.create_documents(
            [document.page_content],
            metadatas=[deepcopy(document.metadata)],
        )
        for chunk_index, chunk in enumerate(source_chunks):
            chunk_metadata = deepcopy(chunk.metadata)
            chunk_metadata["chunk_index"] = chunk_index
            chunks.append(
                Document(
                    page_content=chunk.page_content,
                    metadata=chunk_metadata,
                )
            )

    return chunks


def _resolve_chunk_config(
    *,
    settings: TextSplitterSettings | None,
    chunk_size: int | None,
    chunk_overlap: int | None,
) -> tuple[int, int]:
    if settings is not None and not isinstance(settings, TextSplitterSettings):
        raise TypeError("settings must be a TextSplitterSettings instance.")

    splitter_settings = settings or get_text_splitter_settings()
    resolved_chunk_size = (
        splitter_settings.text_splitter_chunk_size
        if chunk_size is None
        else chunk_size
    )
    resolved_chunk_overlap = (
        splitter_settings.text_splitter_chunk_overlap
        if chunk_overlap is None
        else chunk_overlap
    )
    return resolved_chunk_size, resolved_chunk_overlap


def _validate_chunk_config(*, chunk_size: int, chunk_overlap: int) -> None:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise TypeError("chunk_overlap must be an integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must not be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")
