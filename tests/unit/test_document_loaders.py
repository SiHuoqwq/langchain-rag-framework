"""Tests for PDF, TXT, and Markdown document loading."""

import tempfile
import unittest
from pathlib import Path

from pypdf import PdfWriter

from rag.document_loaders.factory import (
    UnsupportedDocumentTypeError,
    create_document_loader,
    load_documents,
)
from rag.document_loaders.markdown import MarkdownDocumentLoader
from rag.document_loaders.pdf import PDFDocumentLoader
from rag.document_loaders.text import TextDocumentLoader


class DocumentLoaderFactoryTests(unittest.TestCase):
    def test_factory_selects_each_supported_loader(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            paths = {
                root / "sample.pdf": PDFDocumentLoader,
                root / "sample.txt": TextDocumentLoader,
                root / "sample.md": MarkdownDocumentLoader,
                root / "sample.markdown": MarkdownDocumentLoader,
            }

            for file_path, expected_type in paths.items():
                file_path.touch()
                with self.subTest(extension=file_path.suffix):
                    self.assertIsInstance(
                        create_document_loader(file_path),
                        expected_type,
                    )

    def test_factory_rejects_unsupported_extension(self) -> None:
        with self.assertRaises(UnsupportedDocumentTypeError):
            create_document_loader("sample.docx")

    def test_loader_rejects_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            create_document_loader("missing.pdf")


class DocumentLoadingTests(unittest.TestCase):
    def test_txt_is_loaded_with_normalized_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            file_path = Path(temporary_directory) / "knowledge.txt"
            file_path.write_text("Python 检索测试", encoding="utf-8")

            documents = load_documents(file_path)

            self.assertIsInstance(documents, list)
            self.assertEqual(len(documents), 1)
            self.assertEqual(documents[0].page_content, "Python 检索测试")
            self.assertEqual(documents[0].metadata["source"], str(file_path.resolve()))
            self.assertEqual(documents[0].metadata["file_type"], "txt")

    def test_markdown_is_loaded_as_raw_text(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            file_path = Path(temporary_directory) / "knowledge.MD"
            content = "# 标题\n\nMarkdown **内容**"
            file_path.write_text(content, encoding="utf-8")

            documents = load_documents(file_path)

            self.assertEqual(len(documents), 1)
            self.assertEqual(documents[0].page_content, content)
            self.assertEqual(documents[0].metadata["source"], str(file_path.resolve()))
            self.assertEqual(documents[0].metadata["file_type"], "markdown")

    def test_pdf_preserves_page_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            file_path = Path(temporary_directory) / "knowledge.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=72, height=72)
            with file_path.open("wb") as pdf_file:
                writer.write(pdf_file)

            documents = load_documents(file_path)

            self.assertEqual(len(documents), 1)
            self.assertEqual(documents[0].metadata["source"], str(file_path.resolve()))
            self.assertEqual(documents[0].metadata["file_type"], "pdf")
            self.assertEqual(documents[0].metadata["page"], 0)


if __name__ == "__main__":
    unittest.main()
