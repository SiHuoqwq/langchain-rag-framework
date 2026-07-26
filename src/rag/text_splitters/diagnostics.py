"""Privacy-safe metrics for already-split document Chunks."""

from dataclasses import dataclass
import math
import statistics
import unicodedata
from typing import Any

from langchain_core.documents import Document

from rag.embeddings.factory import inspect_embedding_input_lengths


@dataclass(frozen=True, slots=True)
class DistributionStats:
    """Basic deterministic distribution statistics."""

    minimum: int
    maximum: int
    mean: float
    p50: float
    p90: float


@dataclass(frozen=True, slots=True)
class ChunkMetric:
    """One Chunk's bounded metadata and length diagnostics."""

    chunk_index: int
    start_index: int | None
    character_count: int
    token_count: int
    max_token_count: int
    oversized: bool
    boundary_type: str


@dataclass(frozen=True, slots=True)
class OverlapMetric:
    """Exact adjacent suffix/prefix overlap without retaining source text."""

    left_chunk_index: int
    right_chunk_index: int
    character_count: int
    token_count: int
    left_tail_masked: str
    right_head_masked: str


@dataclass(frozen=True, slots=True)
class ChunkingDiagnosticReport:
    """Complete privacy-safe diagnostic result for one split batch."""

    chunk_count: int
    character_stats: DistributionStats
    token_stats: DistributionStats
    chunks: list[ChunkMetric]
    overlaps: list[OverlapMetric]
    duplicate_character_ratio: float
    has_oversized_chunks: bool


def analyze_chunks(
    chunks: list[Document],
    embedding_model: Any,
    *,
    source_documents: list[Document] | None = None,
    boundary_preview_chars: int = 60,
) -> ChunkingDiagnosticReport:
    """Measure Chunk lengths, boundaries, and adjacent exact overlap."""

    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list[Document].")
    if source_documents is not None and not isinstance(source_documents, list):
        raise TypeError("source_documents must be a list[Document] or None.")
    if (
        isinstance(boundary_preview_chars, bool)
        or not isinstance(boundary_preview_chars, int)
        or boundary_preview_chars <= 0
    ):
        raise ValueError("boundary_preview_chars must be a positive integer.")
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, Document):
            raise TypeError(f"chunks[{index}] must be a Document.")

    length_reports = inspect_embedding_input_lengths(
        [chunk.page_content for chunk in chunks],
        embedding_model,
    )
    tokenizer = _get_tokenizer(embedding_model)
    source_texts = _source_text_lookup(source_documents or [])

    chunk_metrics: list[ChunkMetric] = []
    for index, (chunk, length_report) in enumerate(
        zip(chunks, length_reports, strict=True)
    ):
        next_chunk = chunks[index + 1] if index + 1 < len(chunks) else None
        raw_chunk_index = chunk.metadata.get("chunk_index")
        chunk_index = raw_chunk_index if isinstance(raw_chunk_index, int) else index
        raw_start_index = chunk.metadata.get("start_index")
        start_index = (
            raw_start_index
            if isinstance(raw_start_index, int) and not isinstance(raw_start_index, bool)
            else None
        )
        chunk_metrics.append(
            ChunkMetric(
                chunk_index=chunk_index,
                start_index=start_index,
                character_count=len(chunk.page_content),
                token_count=length_report.token_length,
                max_token_count=length_report.max_seq_length,
                oversized=length_report.may_be_truncated,
                boundary_type=_classify_boundary(
                    chunk,
                    next_chunk,
                    source_texts=source_texts,
                ),
            )
        )

    overlaps: list[OverlapMetric] = []
    for left, right in zip(chunks, chunks[1:]):
        if not _same_source_unit(left, right):
            continue
        overlap = longest_suffix_prefix(left.page_content, right.page_content)
        overlap_tokens = _token_count_without_special_tokens(tokenizer, overlap)
        overlaps.append(
            OverlapMetric(
                left_chunk_index=_chunk_index(left),
                right_chunk_index=_chunk_index(right),
                character_count=len(overlap),
                token_count=overlap_tokens,
                left_tail_masked=mask_boundary_text(
                    left.page_content[-boundary_preview_chars:]
                ),
                right_head_masked=mask_boundary_text(
                    right.page_content[:boundary_preview_chars]
                ),
            )
        )

    character_counts = [metric.character_count for metric in chunk_metrics]
    token_counts = [metric.token_count for metric in chunk_metrics]
    total_characters = sum(character_counts)
    total_overlap_characters = sum(metric.character_count for metric in overlaps)
    duplicate_ratio = (
        total_overlap_characters / total_characters
        if total_characters
        else 0.0
    )
    return ChunkingDiagnosticReport(
        chunk_count=len(chunks),
        character_stats=distribution_stats(character_counts),
        token_stats=distribution_stats(token_counts),
        chunks=chunk_metrics,
        overlaps=overlaps,
        duplicate_character_ratio=duplicate_ratio,
        has_oversized_chunks=any(metric.oversized for metric in chunk_metrics),
    )


def distribution_stats(values: list[int]) -> DistributionStats:
    """Return linear-interpolation percentiles for integer observations."""

    if not values:
        return DistributionStats(0, 0, 0.0, 0.0, 0.0)
    normalized = sorted(values)
    return DistributionStats(
        minimum=normalized[0],
        maximum=normalized[-1],
        mean=statistics.fmean(normalized),
        p50=_linear_percentile(normalized, 0.5),
        p90=_linear_percentile(normalized, 0.9),
    )


def longest_suffix_prefix(left: str, right: str) -> str:
    """Return the longest exact suffix of ``left`` that prefixes ``right``."""

    for length in range(min(len(left), len(right)), 0, -1):
        if left[-length:] == right[:length]:
            return left[-length:]
    return ""


def mask_boundary_text(value: str) -> str:
    """Preserve layout and punctuation while hiding readable content."""

    masked: list[str] = []
    for character in value:
        if character == "\n":
            masked.append("\\n")
        elif character == "\t":
            masked.append("\\t")
        elif character == " ":
            masked.append(" ")
        elif "\u4e00" <= character <= "\u9fff":
            masked.append("H")
        elif character.isdigit():
            masked.append("0")
        elif character.isalpha():
            masked.append("A" if ord(character) < 128 else "L")
        elif unicodedata.category(character).startswith(("P", "S")):
            masked.append(character)
        else:
            masked.append(".")
    return "".join(masked)


def report_to_dict(report: ChunkingDiagnosticReport) -> dict[str, Any]:
    """Serialize a report without adding source paths or document bodies."""

    if not isinstance(report, ChunkingDiagnosticReport):
        raise TypeError("report must be a ChunkingDiagnosticReport.")
    return {
        "chunk_count": report.chunk_count,
        "character_stats": _stats_to_dict(report.character_stats),
        "token_stats": _stats_to_dict(report.token_stats),
        "duplicate_character_ratio": report.duplicate_character_ratio,
        "has_oversized_chunks": report.has_oversized_chunks,
        "chunks": [
            {
                "chunk_index": metric.chunk_index,
                "start_index": metric.start_index,
                "character_count": metric.character_count,
                "token_count": metric.token_count,
                "max_token_count": metric.max_token_count,
                "oversized": metric.oversized,
                "boundary_type": metric.boundary_type,
            }
            for metric in report.chunks
        ],
        "overlaps": [
            {
                "left_chunk_index": metric.left_chunk_index,
                "right_chunk_index": metric.right_chunk_index,
                "character_count": metric.character_count,
                "token_count": metric.token_count,
                "left_tail_masked": metric.left_tail_masked,
                "right_head_masked": metric.right_head_masked,
            }
            for metric in report.overlaps
        ],
    }


def _stats_to_dict(stats: DistributionStats) -> dict[str, int | float]:
    return {
        "minimum": stats.minimum,
        "maximum": stats.maximum,
        "mean": stats.mean,
        "p50": stats.p50,
        "p90": stats.p90,
    }


def _linear_percentile(values: list[int], percentile: float) -> float:
    position = (len(values) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(values[lower])
    fraction = position - lower
    return values[lower] + (values[upper] - values[lower]) * fraction


def _get_tokenizer(embedding_model: Any) -> Any:
    client = getattr(embedding_model, "client", None)
    if client is None:
        client = getattr(embedding_model, "_client", None)
    tokenizer = getattr(client, "tokenizer", None)
    if tokenizer is None or not callable(tokenizer):
        raise TypeError("embedding_model must expose a callable Tokenizer.")
    return tokenizer


def _token_count_without_special_tokens(tokenizer: Any, text: str) -> int:
    if not text:
        return 0
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
    )
    input_ids = encoded.get("input_ids")
    if not isinstance(input_ids, list):
        raise TypeError("Tokenizer did not return input_ids as a list.")
    return len(input_ids)


def _source_text_lookup(
    source_documents: list[Document],
) -> dict[tuple[str, object], str]:
    lookup: dict[tuple[str, object], str] = {}
    for index, document in enumerate(source_documents):
        if not isinstance(document, Document):
            raise TypeError(f"source_documents[{index}] must be a Document.")
        lookup[_source_unit_key(document)] = document.page_content
    return lookup


def _classify_boundary(
    chunk: Document,
    next_chunk: Document | None,
    *,
    source_texts: dict[tuple[str, object], str],
) -> str:
    if next_chunk is None or not _same_source_unit(chunk, next_chunk):
        return "document_end"

    start = chunk.metadata.get("start_index")
    next_start = next_chunk.metadata.get("start_index")
    source_text = source_texts.get(_source_unit_key(chunk))
    if (
        isinstance(start, int)
        and not isinstance(start, bool)
        and isinstance(next_start, int)
        and not isinstance(next_start, bool)
        and source_text is not None
    ):
        end = start + len(chunk.page_content)
        if next_start >= end:
            gap = source_text[end:next_start]
            if "\n\n" in gap:
                return "paragraph"
            if "\n" in gap:
                return "line"

    stripped = chunk.page_content.rstrip()
    if stripped.endswith(("。", "！", "？", "；")):
        return "chinese_sentence"
    if stripped.endswith((".", "!", "?")):
        return "english_sentence"
    return "character_fallback"


def _source_unit_key(document: Document) -> tuple[str, object]:
    return (str(document.metadata.get("source", "")), document.metadata.get("page"))


def _same_source_unit(left: Document, right: Document) -> bool:
    return _source_unit_key(left) == _source_unit_key(right)


def _chunk_index(document: Document) -> int:
    value = document.metadata.get("chunk_index")
    return value if isinstance(value, int) and not isinstance(value, bool) else -1


__all__ = [
    "ChunkMetric",
    "ChunkingDiagnosticReport",
    "DistributionStats",
    "OverlapMetric",
    "analyze_chunks",
    "distribution_stats",
    "longest_suffix_prefix",
    "mask_boundary_text",
    "report_to_dict",
]
