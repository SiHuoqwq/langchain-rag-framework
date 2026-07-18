"""Tests for recursive character-based document splitting."""

import copy
import os
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config.settings import Settings, TextSplitterSettings
from rag.text_splitters.factory import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    create_text_splitter,
    split_documents,
)


@patch.dict(os.environ, {}, clear=True)
class TextSplitterFactoryTests(unittest.TestCase):
    def test_factory_creates_recursive_character_splitter(self) -> None:
        settings = TextSplitterSettings(_env_file=None)
        splitter = create_text_splitter(settings=settings)

        self.assertIsInstance(splitter, RecursiveCharacterTextSplitter)
        self.assertEqual(DEFAULT_CHUNK_SIZE, 450)
        self.assertEqual(DEFAULT_CHUNK_OVERLAP, 80)
        self.assertEqual(splitter._chunk_size, DEFAULT_CHUNK_SIZE)
        self.assertEqual(splitter._chunk_overlap, DEFAULT_CHUNK_OVERLAP)

    def test_settings_read_environment_overrides(self) -> None:
        with patch.dict(
            os.environ,
            {
                "TEXT_SPLITTER_CHUNK_SIZE": "120",
                "TEXT_SPLITTER_CHUNK_OVERLAP": "20",
            },
            clear=True,
        ):
            settings = TextSplitterSettings(_env_file=None)

        splitter = create_text_splitter(settings=settings)

        self.assertEqual(splitter._chunk_size, 120)
        self.assertEqual(splitter._chunk_overlap, 20)

    def test_factory_applies_custom_chunk_configuration(self) -> None:
        splitter = create_text_splitter(chunk_size=10, chunk_overlap=2)
        chunks = splitter.split_text("abcdefghijklmnopqrstuvwxyz")

        self.assertTrue(all(len(chunk) <= 10 for chunk in chunks))
        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(previous[-2:], current[:2])

    def test_function_parameters_override_settings(self) -> None:
        settings = TextSplitterSettings(
            text_splitter_chunk_size=20,
            text_splitter_chunk_overlap=4,
            _env_file=None,
        )

        splitter = create_text_splitter(
            settings=settings,
            chunk_size=10,
            chunk_overlap=2,
        )

        self.assertEqual(splitter._chunk_size, 10)
        self.assertEqual(splitter._chunk_overlap, 2)

    def test_application_settings_can_configure_splitter(self) -> None:
        settings = Settings(
            deepseek_api_key="test-key",
            text_splitter_chunk_size=60,
            text_splitter_chunk_overlap=10,
            _env_file=None,
        )

        splitter = create_text_splitter(settings=settings)

        self.assertEqual(splitter._chunk_size, 60)
        self.assertEqual(splitter._chunk_overlap, 10)

    def test_factory_rejects_invalid_configuration(self) -> None:
        invalid_configurations = (
            {"chunk_size": 0, "chunk_overlap": 0},
            {"chunk_size": 10, "chunk_overlap": -1},
            {"chunk_size": 10, "chunk_overlap": 10},
            {"chunk_size": 10, "chunk_overlap": 11},
        )

        for configuration in invalid_configurations:
            with self.subTest(configuration=configuration):
                with self.assertRaises(ValueError):
                    create_text_splitter(**configuration)

    def test_factory_rejects_non_integer_configuration(self) -> None:
        invalid_configurations = (
            {"chunk_size": 10.5, "chunk_overlap": 2},
            {"chunk_size": 10, "chunk_overlap": "2"},
            {"chunk_size": True, "chunk_overlap": 0},
        )

        for configuration in invalid_configurations:
            with self.subTest(configuration=configuration):
                with self.assertRaises(TypeError):
                    create_text_splitter(**configuration)

    def test_settings_reject_invalid_configuration(self) -> None:
        invalid_configurations = (
            {
                "text_splitter_chunk_size": 0,
                "text_splitter_chunk_overlap": 0,
            },
            {
                "text_splitter_chunk_size": 10,
                "text_splitter_chunk_overlap": 10,
            },
            {
                "text_splitter_chunk_size": "invalid",
                "text_splitter_chunk_overlap": 2,
            },
        )

        for configuration in invalid_configurations:
            with self.subTest(configuration=configuration):
                with self.assertRaises(ValueError):
                    TextSplitterSettings(_env_file=None, **configuration)


@patch.dict(os.environ, {}, clear=True)
class DocumentSplittingTests(unittest.TestCase):
    def test_split_documents_returns_document_list(self) -> None:
        documents = [Document(page_content="A" * 25)]

        chunks = split_documents(documents, chunk_size=10, chunk_overlap=2)

        self.assertIsInstance(chunks, list)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(isinstance(chunk, Document) for chunk in chunks))
        self.assertTrue(all(len(chunk.page_content) <= 10 for chunk in chunks))

    def test_split_documents_preserves_and_copies_metadata(self) -> None:
        metadata = {
            "source": "D:/knowledge/example.pdf",
            "file_type": "pdf",
            "page": 3,
            "nested": {"category": "manual"},
        }
        source_document = Document(page_content="B" * 25, metadata=metadata)

        chunks = split_documents(
            [source_document],
            chunk_size=10,
            chunk_overlap=2,
        )

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            for key, value in metadata.items():
                self.assertEqual(chunk.metadata[key], value)
            self.assertIsInstance(chunk.metadata["chunk_index"], int)
            self.assertIsInstance(chunk.metadata["start_index"], int)
            self.assertIsNot(chunk.metadata, source_document.metadata)

        chunks[0].metadata["nested"]["category"] = "changed"
        self.assertEqual(source_document.metadata["nested"]["category"], "manual")

    def test_chunk_indexes_reset_for_each_original_document(self) -> None:
        documents = [
            Document(page_content="A" * 25, metadata={"source": "first.txt"}),
            Document(page_content="B" * 25, metadata={"source": "second.txt"}),
        ]
        snapshots = [
            (document.page_content, copy.deepcopy(document.metadata))
            for document in documents
        ]

        chunks = split_documents(documents, chunk_size=10, chunk_overlap=2)

        for source in ("first.txt", "second.txt"):
            source_chunks = [
                chunk for chunk in chunks if chunk.metadata["source"] == source
            ]
            self.assertEqual(
                [chunk.metadata["chunk_index"] for chunk in source_chunks],
                list(range(len(source_chunks))),
            )
            self.assertEqual(source_chunks[0].metadata["start_index"], 0)

        for document, (content, metadata) in zip(documents, snapshots):
            self.assertEqual(document.page_content, content)
            self.assertEqual(document.metadata, metadata)

    def test_split_documents_keeps_metadata_with_its_source(self) -> None:
        documents = [
            Document(page_content="C" * 12, metadata={"source": "first.txt"}),
            Document(page_content="D" * 12, metadata={"source": "second.md"}),
        ]

        chunks = split_documents(documents, chunk_size=10, chunk_overlap=2)

        sources = {chunk.metadata["source"] for chunk in chunks}
        self.assertEqual(sources, {"first.txt", "second.md"})

    def test_split_documents_accepts_empty_input(self) -> None:
        self.assertEqual(split_documents([]), [])


if __name__ == "__main__":
    unittest.main()
