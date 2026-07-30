"""Network-free tests for Streamlit upload and rendering helpers."""

from pathlib import Path
import tempfile
import unittest

from langchain_core.documents import Document

from app.ui_helpers import (
    UploadValidationError,
    build_document_key,
    format_source_title,
    get_source_preview,
    redact_sensitive_text,
    safe_error_message,
    save_uploaded_file,
    secure_upload_filename,
    validate_upload_extension,
    validate_upload_size,
)
from rag.chains import RagResult, RagSource
from rag.config.settings import UiSettings
from tests.support.secrets import high_risk_test_token


class FakeUpload:
    def __init__(
        self,
        name: str | None,
        content: bytes,
        content_type: str = "text/plain",
    ) -> None:
        self.name = name
        self.type = content_type
        self.size = len(content)
        self._content = content

    def getvalue(self) -> bytes:
        return self._content


def make_source() -> RagSource:
    return RagSource(
        source_id="S1",
        source="D:/private/knowledge/product-manual.pdf",
        document_key="uploads/product-manual.pdf",
        page=2,
        chunk_index=4,
        start_index=120,
        score=0.12,
    )


class UiHelpersTests(unittest.TestCase):
    def test_safe_filename_normalizes_basename_and_extension(self) -> None:
        self.assertEqual(
            secure_upload_filename("产品 手册.PDF"),
            "产品-手册.pdf",
        )
        self.assertEqual(
            secure_upload_filename("CON.txt"),
            "uploaded-document.txt",
        )
        self.assertEqual(
            secure_upload_filename(None, fallback_extension="txt"),
            "uploaded-document.txt",
        )
        self.assertEqual(
            secure_upload_filename(""),
            "uploaded-document.txt",
        )

    def test_path_traversal_is_rejected(self) -> None:
        for name in ("../secret.txt", "..\\secret.txt", "folder/file.md"):
            with self.subTest(name=name), self.assertRaises(UploadValidationError):
                secure_upload_filename(name)

    def test_extension_validation_rejects_unsupported_files(self) -> None:
        for extension in (".pdf", "txt", ".md", ".markdown"):
            with self.subTest(extension=extension):
                self.assertTrue(validate_upload_extension(extension).startswith("."))
        with self.assertRaisesRegex(UploadValidationError, "不支持"):
            validate_upload_extension(".docx")

    def test_file_size_validation_rejects_empty_and_oversized_files(self) -> None:
        with self.assertRaisesRegex(UploadValidationError, "空文件"):
            validate_upload_size(0, 20)
        with self.assertRaisesRegex(UploadValidationError, "超过"):
            validate_upload_size(2 * 1024 * 1024, 1)
        validate_upload_size(1024, 1)

    def test_upload_size_setting_requires_positive_integer(self) -> None:
        self.assertEqual(
            UiSettings(MAX_UPLOAD_SIZE_MB="20", _env_file=None).max_upload_size_mb,
            20,
        )
        for value in (0, -1, True, "1.5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                UiSettings(MAX_UPLOAD_SIZE_MB=value, _env_file=None)

    def test_document_key_is_stable_and_case_normalized(self) -> None:
        self.assertEqual(
            build_document_key("Product-Manual.PDF"),
            "uploads/product-manual.pdf",
        )
        self.assertEqual(
            build_document_key("product-manual.pdf"),
            "uploads/product-manual.pdf",
        )

    def test_source_title_hides_absolute_path(self) -> None:
        title = format_source_title(make_source())
        self.assertEqual(title, "[S1] product-manual.pdf · 第 3 页 · Chunk 4")
        self.assertNotIn("D:/private", title)

    def test_sensitive_error_text_is_redacted(self) -> None:
        secret = high_risk_test_token()
        redacted = redact_sensitive_text(
            f"DEEPSEEK_API_KEY={secret}; api_key: {secret}",
            secret_values=(secret,),
        )
        self.assertNotIn(secret, redacted)
        self.assertNotIn(secret, safe_error_message(RuntimeError(secret)))

    def test_save_rejects_empty_upload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(UploadValidationError):
                save_uploaded_file(
                    FakeUpload("empty.txt", b""),
                    directory,
                    max_size_mb=1,
                )
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_preview_uses_only_bounded_used_document(self) -> None:
        used = Document(page_content="A" * 800, metadata={"source": "used.txt"})
        excluded = Document(page_content="SECRET", metadata={"source": "excluded.txt"})
        result = RagResult(
            question="question",
            answer="answer",
            sources=[make_source()],
            retrieved_documents=[used, excluded],
            used_documents=[used],
            retrieval_count=2,
            refused_due_to_no_context=False,
        )

        preview = get_source_preview(result, "S1", max_chars=500)

        self.assertEqual(len(preview or ""), 501)
        self.assertTrue((preview or "").endswith("…"))
        self.assertNotIn("SECRET", preview or "")


if __name__ == "__main__":
    unittest.main()
