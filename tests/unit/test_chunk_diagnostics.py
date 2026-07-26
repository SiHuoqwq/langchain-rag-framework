"""Tests for privacy-safe offline Chunk diagnostics."""

from types import SimpleNamespace
import unittest

from langchain_core.documents import Document

from rag.text_splitters import diagnostics
from rag.text_splitters.diagnostics import (
    analyze_chunks,
    longest_suffix_prefix,
    mask_boundary_text,
)


class CharacterTokenizer:
    """Small deterministic tokenizer used without model or network access."""

    def __call__(
        self,
        text,
        *,
        add_special_tokens,
        truncation,
        return_attention_mask,
    ):
        del truncation, return_attention_mask
        special_tokens = 2 if add_special_tokens else 0
        return {"input_ids": list(range(len(text) + special_tokens))}


class FakeEmbeddingModel:
    def __init__(self, *, max_seq_length: int = 10) -> None:
        self._client = SimpleNamespace(
            tokenizer=CharacterTokenizer(),
            max_seq_length=max_seq_length,
        )


class ChunkDiagnosticTests(unittest.TestCase):
    def test_longest_suffix_prefix_returns_exact_overlap(self) -> None:
        self.assertEqual(longest_suffix_prefix("甲乙丙丁", "丙丁戊己"), "丙丁")
        self.assertEqual(longest_suffix_prefix("没有", "重叠"), "")

    def test_analyze_chunks_reports_distribution_overlap_and_oversized_status(
        self,
    ) -> None:
        chunks = [
            Document(
                page_content="甲乙丙丁。",
                metadata={
                    "source": "guide.md",
                    "chunk_index": 0,
                    "start_index": 0,
                },
            ),
            Document(
                page_content="丁。戊己庚辛",
                metadata={
                    "source": "guide.md",
                    "chunk_index": 1,
                    "start_index": 3,
                },
            ),
        ]
        source_documents = [
            Document(page_content="甲乙丙丁。戊己庚辛", metadata={"source": "guide.md"})
        ]

        report = analyze_chunks(
            chunks,
            FakeEmbeddingModel(max_seq_length=7),
            source_documents=source_documents,
        )

        self.assertEqual(report.chunk_count, 2)
        self.assertEqual(report.character_stats.minimum, 5)
        self.assertEqual(report.character_stats.maximum, 6)
        self.assertEqual(report.character_stats.mean, 5.5)
        self.assertEqual(report.character_stats.p50, 5.5)
        self.assertEqual(report.character_stats.p90, 5.9)
        self.assertEqual(report.token_stats.minimum, 7)
        self.assertEqual(report.token_stats.maximum, 8)
        self.assertEqual(report.overlaps[0].character_count, 2)
        self.assertEqual(report.overlaps[0].token_count, 2)
        self.assertAlmostEqual(report.duplicate_character_ratio, 2 / 11)
        self.assertEqual(report.chunks[0].boundary_type, "chinese_sentence")
        self.assertFalse(report.chunks[0].oversized)
        self.assertTrue(report.chunks[1].oversized)
        self.assertTrue(report.has_oversized_chunks)

    def test_analyze_chunks_classifies_paragraph_gap(self) -> None:
        chunks = [
            Document(
                page_content="第一段内容",
                metadata={
                    "source": "guide.md",
                    "chunk_index": 0,
                    "start_index": 0,
                },
            ),
            Document(
                page_content="第二段内容",
                metadata={
                    "source": "guide.md",
                    "chunk_index": 1,
                    "start_index": 7,
                },
            ),
        ]
        source_documents = [
            Document(
                page_content="第一段内容\n\n第二段内容",
                metadata={"source": "guide.md"},
            )
        ]

        report = analyze_chunks(
            chunks,
            FakeEmbeddingModel(),
            source_documents=source_documents,
        )

        self.assertEqual(report.chunks[0].boundary_type, "paragraph")
        self.assertEqual(report.overlaps[0].character_count, 0)

    def test_mask_boundary_text_hides_letters_digits_and_cjk(self) -> None:
        masked = mask_boundary_text("秘密ABC123。")

        self.assertEqual(masked, "HHAAA000。")
        self.assertNotIn("秘密", masked)
        self.assertNotIn("ABC", masked)
        self.assertNotIn("123", masked)

    def test_report_serialization_contains_metrics_without_document_text(self) -> None:
        chunks = [
            Document(
                page_content="机密正文。",
                metadata={
                    "source": "D:/private/secret.md",
                    "chunk_index": 0,
                    "start_index": 0,
                },
            )
        ]
        report = analyze_chunks(chunks, FakeEmbeddingModel())

        payload = diagnostics.report_to_dict(report)
        rendered = str(payload)

        self.assertEqual(payload["chunk_count"], 1)
        self.assertIn("token_stats", payload)
        self.assertIn("chunks", payload)
        self.assertNotIn("机密正文", rendered)
        self.assertNotIn("D:/private", rendered)


if __name__ == "__main__":
    unittest.main()
