"""Tests for document cleaning, validation, and batch preprocessing."""

import unittest

from langchain_core.documents import Document

from rag.preprocessing import preprocess_documents
from rag.preprocessing.cleaner import DocumentCleaner
from rag.preprocessing.validator import DocumentValidator


class DocumentCleanerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cleaner = DocumentCleaner()

    def test_normalizes_windows_and_legacy_line_endings(self) -> None:
        cleaned = self.cleaner.clean(
            Document(page_content="first\r\nsecond\rthird\nfourth")
        )

        self.assertEqual(cleaned.page_content, "first\nsecond\nthird\nfourth")

    def test_trims_each_line_and_compresses_spaces(self) -> None:
        cleaned = self.cleaner.clean(
            Document(page_content="  First   line  \n  Second    line  ")
        )

        self.assertEqual(cleaned.page_content, "First line\nSecond line")

    def test_compresses_excessive_blank_lines(self) -> None:
        cleaned = self.cleaner.clean(
            Document(page_content="First\n\n\n\nSecond")
        )

        self.assertEqual(cleaned.page_content, "First\n\nSecond")

    def test_preserves_markdown_and_code_block_content(self) -> None:
        content = (
            "  # 标题  \n\n"
            "```python\n"
            "if True:\n"
            "    print('x  y')\n"
            "```\n\n"
            "  - 列表项  "
        )

        cleaned = self.cleaner.clean(Document(page_content=content))

        self.assertIn("# 标题", cleaned.page_content)
        self.assertIn("```python", cleaned.page_content)
        self.assertIn("    print('x  y')", cleaned.page_content)
        self.assertIn("- 列表项", cleaned.page_content)

    def test_preserves_metadata_adds_cleaning_info_and_does_not_mutate_source(
        self,
    ) -> None:
        original_metadata = {
            "source": "manual.pdf",
            "file_type": "pdf",
            "page": 2,
            "nested": {"category": "guide"},
        }
        original = Document(
            id="doc-1",
            page_content="  Original   content  ",
            metadata=original_metadata,
        )

        cleaned = self.cleaner.clean(original)
        cleaned.metadata["nested"]["category"] = "changed"

        self.assertIsNot(cleaned, original)
        self.assertEqual(cleaned.id, "doc-1")
        self.assertEqual(original.page_content, "  Original   content  ")
        self.assertEqual(original.metadata, original_metadata)
        self.assertEqual(cleaned.metadata["source"], "manual.pdf")
        self.assertEqual(cleaned.metadata["file_type"], "pdf")
        self.assertEqual(cleaned.metadata["page"], 2)
        self.assertEqual(
            cleaned.metadata["original_length"],
            len(original.page_content),
        )
        self.assertEqual(
            cleaned.metadata["cleaned_length"],
            len(cleaned.page_content),
        )
        self.assertIs(cleaned.metadata["preprocessed"], True)


class DocumentValidatorTests(unittest.TestCase):
    def test_rejects_empty_document(self) -> None:
        result = DocumentValidator(min_content_length=0).validate(
            Document(page_content="")
        )

        self.assertFalse(result.is_valid)
        self.assertEqual(result.issues[0].code, "empty_content")
        self.assertTrue(result.reasons)

    def test_rejects_whitespace_only_document(self) -> None:
        result = DocumentValidator(min_content_length=0).validate(
            Document(page_content=" \n\t ")
        )

        self.assertFalse(result.is_valid)
        self.assertIn("empty_content", {issue.code for issue in result.issues})

    def test_rejects_content_below_configured_minimum(self) -> None:
        result = DocumentValidator(min_content_length=5).validate(
            Document(page_content="四字ab"[:4])
        )

        self.assertFalse(result.is_valid)
        self.assertEqual(result.issues[0].code, "content_too_short")

    def test_accepts_valid_chinese_and_english_content(self) -> None:
        validator = DocumentValidator(min_content_length=5)

        for content in ("这是合法的中文内容。", "This is valid English content."):
            with self.subTest(content=content):
                result = validator.validate(Document(page_content=content))
                self.assertTrue(result.is_valid)
                self.assertEqual(result.issues, ())

    def test_rejects_excessive_control_characters(self) -> None:
        validator = DocumentValidator(max_control_char_ratio=0.10)

        result = validator.validate(Document(page_content="valid\x00\x01"))

        self.assertFalse(result.is_valid)
        self.assertEqual(result.control_char_count, 2)
        self.assertIn(
            "excessive_control_characters",
            {issue.code for issue in result.issues},
        )

    def test_accepts_zero_minimum_for_nonempty_content(self) -> None:
        result = DocumentValidator(min_content_length=0).validate(
            Document(page_content="x")
        )

        self.assertTrue(result.is_valid)

    def test_rejects_invalid_configuration(self) -> None:
        invalid_values = (
            ({"min_content_length": -1}, ValueError),
            ({"min_content_length": 1.5}, TypeError),
            ({"min_content_length": True}, TypeError),
            ({"max_control_char_ratio": -0.01}, ValueError),
            ({"max_control_char_ratio": 1.01}, ValueError),
            ({"max_control_char_ratio": "0.05"}, TypeError),
            ({"max_control_char_ratio": True}, TypeError),
        )

        for arguments, expected_error in invalid_values:
            with self.subTest(arguments=arguments):
                with self.assertRaises(expected_error):
                    DocumentValidator(**arguments)


class PreprocessingPipelineTests(unittest.TestCase):
    def test_batch_separates_accepted_and_rejected_documents(self) -> None:
        documents = [
            Document(page_content="  合法的中文内容。  ", metadata={"source": "valid.md"}),
            Document(page_content="   ", metadata={"source": "empty.txt"}),
            Document(page_content="短", metadata={"source": "short.txt"}),
        ]

        result = preprocess_documents(documents, min_content_length=5)

        self.assertEqual(len(result.accepted_documents), 1)
        self.assertEqual(len(result.rejected_documents), 2)
        self.assertEqual(
            result.accepted_documents[0].metadata["source"],
            "valid.md",
        )
        self.assertTrue(
            all(rejection.reasons for rejection in result.rejected_documents)
        )
        rejected_codes = {
            rejection.validation.issues[0].code
            for rejection in result.rejected_documents
        }
        self.assertEqual(rejected_codes, {"empty_content", "content_too_short"})

    def test_empty_document_list_is_supported(self) -> None:
        result = preprocess_documents([])

        self.assertEqual(result.accepted_documents, [])
        self.assertEqual(result.rejected_documents, [])

    def test_preprocessing_does_not_modify_input_documents(self) -> None:
        source = Document(
            page_content="  keep   source content  ",
            metadata={"source": "original.txt"},
        )

        result = preprocess_documents([source], min_content_length=1)

        self.assertEqual(source.page_content, "  keep   source content  ")
        self.assertNotIn("original_length", source.metadata)
        self.assertEqual(
            result.accepted_documents[0].page_content,
            "keep source content",
        )

    def test_duplicate_detection_is_not_performed(self) -> None:
        documents = [
            Document(page_content="same content", metadata={"source": "first.txt"}),
            Document(page_content="same content", metadata={"source": "second.txt"}),
        ]

        result = preprocess_documents(documents, min_content_length=1)

        self.assertEqual(len(result.accepted_documents), 2)
        self.assertEqual(result.rejected_documents, [])


if __name__ == "__main__":
    unittest.main()
