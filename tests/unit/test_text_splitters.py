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

    def test_factory_configures_multilingual_sentence_separators(self) -> None:
        splitter = create_text_splitter(
            settings=TextSplitterSettings(_env_file=None)
        )

        self.assertEqual(
            splitter._separators,
            [
                "\n\n",
                "\n",
                "[。！？；]",
                "[.!?]\\s+",
                " ",
                "",
            ],
        )
        self.assertEqual(splitter._keep_separator, "end")
        self.assertIs(splitter._is_separator_regex, True)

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
    @staticmethod
    def _long_chinese_paragraph() -> str:
        sentence_stems = (
            "知识库会先清洗输入内容，再根据自然边界组织可检索片段",
            "当用户提出跨句问题时，检索结果是否保留上下文非常重要",
            "中文文本不能只依赖空格判断句子边界，否则容易在语义中间切断",
            "合理的重叠可以让前一段信息在下一个片段中继续出现",
        )
        punctuation = ("。", "？", "！", "；")
        return "".join(
            f"{sentence_stems[index % len(sentence_stems)]}{index + 1}{punctuation[index % 4]}"
            for index in range(16)
        )

    @staticmethod
    def _longest_suffix_prefix(left: str, right: str) -> str:
        for length in range(min(len(left), len(right)), 0, -1):
            if left[-length:] == right[:length]:
                return left[-length:]
        return ""

    @staticmethod
    def _assert_source_content_is_covered(
        source: str,
        chunks: list[Document],
    ) -> None:
        covered = [False] * len(source)
        for chunk in chunks:
            start = chunk.metadata["start_index"]
            content = chunk.page_content
            if source[start : start + len(content)] != content:
                raise AssertionError("Chunk content does not match its start_index.")
            for index in range(start, start + len(content)):
                covered[index] = True
        if not all(covered):
            raise AssertionError("One or more source characters were lost.")

    def test_chinese_multisentence_paragraph_uses_natural_boundaries_and_overlap(
        self,
    ) -> None:
        content = self._long_chinese_paragraph()

        chunks = split_documents(
            [Document(page_content=content, metadata={"source": "chinese.txt"})],
            chunk_size=450,
            chunk_overlap=80,
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.page_content) <= 450 for chunk in chunks))
        self.assertTrue(
            all(
                chunk.page_content.endswith(("。", "！", "？", "；"))
                for chunk in chunks[:-1]
            )
        )
        for punctuation in ("。", "！", "？", "；"):
            self.assertEqual(
                sum(chunk.page_content.count(punctuation) for chunk in chunks)
                - sum(
                    self._longest_suffix_prefix(left.page_content, right.page_content)
                    .count(punctuation)
                    for left, right in zip(chunks, chunks[1:])
                ),
                content.count(punctuation),
            )
        overlaps = [
            self._longest_suffix_prefix(left.page_content, right.page_content)
            for left, right in zip(chunks, chunks[1:])
        ]
        self.assertTrue(any(overlaps))
        self._assert_source_content_is_covered(content, chunks)

    def test_chinese_overlong_sentence_falls_back_to_characters_without_loss(
        self,
    ) -> None:
        content = "这是一个没有任何句号换行或空格的超长中文句子" * 60

        chunks = split_documents(
            [Document(page_content=content, metadata={"source": "long.txt"})],
            chunk_size=450,
            chunk_overlap=80,
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(chunk.page_content) <= 450 for chunk in chunks))
        self._assert_source_content_is_covered(content, chunks)

    def test_markdown_structure_remains_ordered_without_tiny_fragments(self) -> None:
        markdown = """# 一级标题

这是第一段中文说明。它包含多个句子！也会提出一个问题？最后给出结论；

## 二级标题

- 第一项包含中文内容，并保持列表顺序。
- 第二项 includes an English sentence. It remains readable!
- 第三项继续补充说明，避免列表被切成无意义字符。

这是结尾段落。""" * 4

        chunks = split_documents(
            [Document(page_content=markdown, metadata={"source": "guide.md"})],
            chunk_size=450,
            chunk_overlap=80,
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(chunk.page_content) <= 450 for chunk in chunks))
        self.assertTrue(all(len(chunk.page_content) >= 60 for chunk in chunks[:-1]))
        self.assertEqual(
            sorted(chunk.metadata["start_index"] for chunk in chunks),
            [chunk.metadata["start_index"] for chunk in chunks],
        )
        self._assert_source_content_is_covered(markdown, chunks)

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
