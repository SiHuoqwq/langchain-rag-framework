"""Integration test for loader -> preprocessing -> splitter ordering."""

import copy
import re
import tempfile
import unittest
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from rag.document_loaders import load_documents
from rag.preprocessing import preprocess_documents
from rag.text_splitters import split_documents


class DocumentIngestionFlowTests(unittest.TestCase):
    def test_loader_preprocessing_splitter_flow(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            text_path = root / "knowledge.txt"
            pdf_path = root / "manual.pdf"
            markdown_path = root / "guide.md"
            rejected_path = root / "blank.txt"

            text_path.write_text(self._dirty_long_text(), encoding="utf-8")
            self._write_text_pdf(pdf_path)
            markdown_path.write_text(
                self._markdown_document(),
                encoding="utf-8",
            )
            rejected_path.write_text("  \r\n \r\n   ", encoding="utf-8")

            documents = [
                *load_documents(text_path),
                *load_documents(pdf_path),
                *load_documents(markdown_path),
                *load_documents(rejected_path),
            ]
            original_snapshots = [
                (document.page_content, copy.deepcopy(document.metadata))
                for document in documents
            ]

            # 正确且必须保持的摄入顺序：Loader -> Preprocessing -> Splitter。
            preprocessing_result = preprocess_documents(documents)

            chunks = split_documents(
                preprocessing_result.accepted_documents
            )

            # 预处理创建新对象，不修改 Loader 返回的原始 Document。
            for document, (original_content, original_metadata) in zip(
                documents, original_snapshots
            ):
                self.assertEqual(document.page_content, original_content)
                self.assertEqual(document.metadata, original_metadata)

            self.assertEqual(len(preprocessing_result.accepted_documents), 3)
            self.assertEqual(len(preprocessing_result.rejected_documents), 1)
            self.assertEqual(
                preprocessing_result.rejected_documents[0].document.metadata["source"],
                str(rejected_path.resolve()),
            )

            # 空白、CRLF/CR、多余空格和过多空行在计算 Chunk 边界前已消除。
            for document in preprocessing_result.accepted_documents:
                self._assert_content_is_normalized(document.page_content)

            self.assertGreater(len(chunks), 2)
            chunk_sources = {chunk.metadata["source"] for chunk in chunks}
            self.assertNotIn(str(rejected_path.resolve()), chunk_sources)
            self.assertIn(str(text_path.resolve()), chunk_sources)
            self.assertIn(str(pdf_path.resolve()), chunk_sources)
            self.assertIn(str(markdown_path.resolve()), chunk_sources)

            # Text Splitter 深拷贝并保留 Loader 与 Preprocessing 的 Metadata。
            for chunk in chunks:
                self.assertIn("source", chunk.metadata)
                self.assertIn("file_type", chunk.metadata)
                self.assertIs(chunk.metadata["preprocessed"], True)
                self.assertIn("original_length", chunk.metadata)
                self.assertIn("cleaned_length", chunk.metadata)
                self.assertIsInstance(chunk.metadata["chunk_index"], int)
                self.assertIsInstance(chunk.metadata["start_index"], int)
                self._assert_content_is_normalized(chunk.page_content)

            for source in chunk_sources:
                source_chunks = [
                    chunk
                    for chunk in chunks
                    if chunk.metadata["source"] == source
                ]
                self.assertEqual(
                    [chunk.metadata["chunk_index"] for chunk in source_chunks],
                    list(range(len(source_chunks))),
                )

            pdf_chunks = [
                chunk
                for chunk in chunks
                if chunk.metadata["source"] == str(pdf_path.resolve())
            ]
            self.assertTrue(pdf_chunks)
            self.assertTrue(
                all(chunk.metadata["file_type"] == "pdf" for chunk in pdf_chunks)
            )
            self.assertTrue(all(chunk.metadata["page"] == 0 for chunk in pdf_chunks))

            markdown_chunks = [
                chunk
                for chunk in chunks
                if chunk.metadata["source"] == str(markdown_path.resolve())
            ]
            self.assertGreater(len(markdown_chunks), 1)
            self.assertTrue(
                all(
                    chunk.metadata["file_type"] == "markdown"
                    for chunk in markdown_chunks
                )
            )
            self.assertTrue(
                any(
                    left.page_content[-1:] in {"。", "！", "？", "；"}
                    for left in markdown_chunks[:-1]
                )
            )

    @staticmethod
    def _dirty_long_text() -> str:
        paragraph = (
            "  This   integration   document verifies that preprocessing happens "
            "before recursive splitting and preserves all source metadata.  "
        )
        return (paragraph + "\r\n\r\n\r\n\r\n") * 12

    @staticmethod
    def _markdown_document() -> str:
        paragraph = (
            "这一段用于验证 Markdown Loader、预处理和统一切分器。"
            "它包含多个中文句子！切分点会优先选择自然边界？"
            "列表和标题仍应保持顺序；"
        )
        return (
            "# 摄入流程\n\n"
            + paragraph * 8
            + "\n\n## 检查项\n\n"
            + "- 保留标题\n- 保留列表\n- 保留中文标点\n"
        )

    @staticmethod
    def _assert_content_is_normalized(content: str) -> None:
        if not content:
            raise AssertionError("Accepted content must not be empty.")
        if "\r" in content:
            raise AssertionError("Carriage returns must be normalized before splitting.")
        if re.search(r" {2,}", content):
            raise AssertionError("Consecutive spaces must be cleaned before splitting.")
        if "\n\n\n" in content:
            raise AssertionError("Excessive blank lines must be cleaned before splitting.")
        for line in content.split("\n"):
            if line != line.strip():
                raise AssertionError("Line-edge whitespace must be cleaned before splitting.")

    @staticmethod
    def _write_text_pdf(file_path: Path) -> None:
        """Create a one-page text PDF using the already-required pypdf package."""

        writer = PdfWriter()
        page = writer.add_blank_page(width=612, height=792)

        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_reference = writer._add_object(font)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): font_reference}
                )
            }
        )

        content_stream = DecodedStreamObject()
        content_stream.set_data(
            b"BT /F1 12 Tf 72 720 Td "
            b"(PDF integration content preserves page metadata through the flow.) "
            b"Tj ET"
        )
        page[NameObject("/Contents")] = writer._add_object(content_stream)

        with file_path.open("wb") as pdf_file:
            writer.write(pdf_file)


if __name__ == "__main__":
    unittest.main()
