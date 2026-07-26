"""Tests for logical document lifecycle operations."""

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from langchain_core.documents import Document

from rag.services.document_service import (
    DocumentNotFoundError,
    DocumentService,
    InvalidDocumentKeyError,
)


class FakeDocumentStore:
    def __init__(self, documents: list[Document] | None = None) -> None:
        self.documents = list(documents or [])
        self.deleted_filters: list[dict[str, str]] = []

    def get_documents_by_filter(
        self,
        metadata_filter: dict[str, str] | None = None,
    ) -> list[Document]:
        if metadata_filter is None:
            return list(self.documents)
        return [
            document
            for document in self.documents
            if all(
                document.metadata.get(key) == value
                for key, value in metadata_filter.items()
            )
        ]

    def delete_by_filter(self, metadata_filter: dict[str, str]) -> list[str]:
        matches = self.get_documents_by_filter(metadata_filter)
        self.deleted_filters.append(dict(metadata_filter))
        self.documents = [
            document
            for document in self.documents
            if document not in matches
        ]
        return [f"id-{index}" for index, _ in enumerate(matches)]


class DocumentServiceTests(unittest.TestCase):
    def test_list_groups_chunks_and_derives_legacy_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            upload_root = Path(temporary_directory)
            source = upload_root / "stored.md"
            source.write_text("legacy body", encoding="utf-8")
            store = FakeDocumentStore(
                [
                    Document(
                        page_content="first",
                        metadata={
                            "document_key": "uploads/guide.md",
                            "source": str(source),
                            "file_type": "markdown",
                            "chunk_index": 0,
                        },
                    ),
                    Document(
                        page_content="second",
                        metadata={
                            "document_key": "uploads/guide.md",
                            "source": str(source),
                            "file_type": "markdown",
                            "chunk_index": 1,
                        },
                    ),
                ]
            )

            documents = DocumentService(
                vector_store=store,
                upload_directory=upload_root,
            ).list_documents()

            self.assertEqual(len(documents), 1)
            item = documents[0]
            self.assertEqual(item.document_key, "uploads/guide.md")
            self.assertEqual(item.original_filename, "guide.md")
            self.assertEqual(item.file_type, "markdown")
            self.assertEqual(item.file_size, source.stat().st_size)
            self.assertEqual(item.chunk_count, 2)
            self.assertEqual(item.status, "ready")
            datetime.fromisoformat(item.created_at)
            datetime.fromisoformat(item.updated_at)

    def test_list_prefers_explicit_lifecycle_metadata(self) -> None:
        created = datetime(2026, 1, 2, tzinfo=timezone.utc).isoformat()
        updated = datetime(2026, 1, 3, tzinfo=timezone.utc).isoformat()
        store = FakeDocumentStore(
            [
                Document(
                    page_content="chunk",
                    metadata={
                        "document_key": "uploads/product.txt",
                        "source": "D:/internal/random.txt",
                        "original_filename": "Product.txt",
                        "file_type": "txt",
                        "file_size": 123,
                        "created_at": created,
                        "updated_at": updated,
                        "status": "ready",
                    },
                )
            ]
        )

        item = DocumentService(
            vector_store=store,
            upload_directory="D:/uploads",
        ).list_documents()[0]

        self.assertEqual(item.original_filename, "Product.txt")
        self.assertEqual(item.file_size, 123)
        self.assertEqual(item.created_at, created)
        self.assertEqual(item.updated_at, updated)

    def test_delete_removes_vectors_and_only_files_under_upload_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            uploads = root / "uploads"
            uploads.mkdir()
            inside = uploads / "stored.md"
            outside = root / "outside.md"
            inside.write_text("inside", encoding="utf-8")
            outside.write_text("outside", encoding="utf-8")
            store = FakeDocumentStore(
                [
                    Document(
                        page_content="one",
                        metadata={
                            "document_key": "uploads/guide.md",
                            "source": str(inside),
                        },
                    ),
                    Document(
                        page_content="two",
                        metadata={
                            "document_key": "uploads/guide.md",
                            "source": str(outside),
                        },
                    ),
                ]
            )

            result = DocumentService(
                vector_store=store,
                upload_directory=uploads,
            ).delete_document("uploads/guide.md")

            self.assertEqual(result.deleted_chunk_count, 2)
            self.assertEqual(result.deleted_file_count, 1)
            self.assertFalse(inside.exists())
            self.assertTrue(outside.exists())
            self.assertEqual(
                store.deleted_filters,
                [{"document_key": "uploads/guide.md"}],
            )

    def test_delete_missing_and_traversal_fail_without_store_mutation(self) -> None:
        store = FakeDocumentStore()
        service = DocumentService(
            vector_store=store,
            upload_directory="D:/uploads",
        )

        with self.assertRaises(DocumentNotFoundError):
            service.delete_document("uploads/missing.md")
        for unsafe_key in (
            "../secret.md",
            "uploads/../secret.md",
            "uploads/subdir/secret.md",
            "uploads\\secret.md",
            "/uploads/secret.md",
        ):
            with self.subTest(unsafe_key=unsafe_key):
                with self.assertRaises(InvalidDocumentKeyError):
                    service.delete_document(unsafe_key)
        self.assertEqual(store.deleted_filters, [])


if __name__ == "__main__":
    unittest.main()
