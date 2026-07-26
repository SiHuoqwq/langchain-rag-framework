"""Network-free unit tests for the LCEL RAG Chain."""

import copy
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from rag.chains import (
    NO_CONTEXT_ANSWER,
    create_rag_chain,
    format_context,
)
from rag.config.settings import RagSettings
from rag.retrievers import RetrievalResult, RetrievedDocument


def make_document(content: str, source: str = "D:/knowledge/manual.pdf") -> Document:
    return Document(
        page_content=content,
        metadata={
            "source": source,
            "file_type": "pdf",
            "page": 3,
            "chunk_index": 1,
            "start_index": 120,
        },
    )


class RecordingModels:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.retriever_calls: list[str] = []
        self.llm_calls: list[object] = []

        self.retriever = RunnableLambda(self._retrieve)
        self.llm = RunnableLambda(self._answer)

    def _retrieve(self, question: str) -> list[Document]:
        self.retriever_calls.append(question)
        return list(self.documents)

    def _answer(self, prompt_value: object) -> AIMessage:
        self.llm_calls.append(prompt_value)
        return AIMessage(content="根据 [S1]，RAG 是检索增强生成。")


class RagChainTests(unittest.TestCase):
    def test_retrieval_question_is_separate_from_original_prompt_question(self) -> None:
        document = make_document("切分器会优先按自然语言边界递归切分。")
        models = RecordingModels([document])
        chain = create_rag_chain(models.retriever, models.llm)

        result = chain.invoke(
            {
                "question": "那它有什么限制？",
                "retrieval_question": (
                    "RecursiveCharacterTextSplitter 有什么限制？"
                ),
                "contextualization_used": True,
            }
        )

        self.assertEqual(
            models.retriever_calls,
            ["RecursiveCharacterTextSplitter 有什么限制？"],
        )
        self.assertEqual(result.question, "那它有什么限制？")
        self.assertEqual(
            result.retrieval_question,
            "RecursiveCharacterTextSplitter 有什么限制？",
        )
        self.assertTrue(result.contextualization_used)
        rendered = "\n".join(
            message.content
            for message in models.llm_calls[0].to_messages()
        )
        self.assertIn("那它有什么限制？", rendered)
        self.assertNotIn(
            "RecursiveCharacterTextSplitter 有什么限制？",
            rendered,
        )

    def test_normal_question_retrieval_prompt_llm_and_result(self) -> None:
        document = make_document("RAG 是检索增强生成。")
        models = RecordingModels([document])
        snapshots = (document.page_content, copy.deepcopy(document.metadata))
        chain = create_rag_chain(
            models.retriever,
            models.llm,
            RagSettings(rag_max_context_chars=12000, _env_file=None),
        )

        result = chain.invoke("什么是 RAG？")

        self.assertEqual(result.question, "什么是 RAG？")
        self.assertEqual(result.answer, "根据 [S1]，RAG 是检索增强生成。")
        self.assertFalse(result.refused_due_to_no_context)
        self.assertEqual(result.retrieval_count, 1)
        self.assertEqual(result.retrieved_documents, [document])
        self.assertEqual(result.used_documents, [document])
        self.assertEqual(len(result.sources), 1)
        self.assertEqual(result.sources[0].source_id, "S1")
        self.assertEqual(result.sources[0].source, "D:/knowledge/manual.pdf")
        self.assertEqual(result.sources[0].page, 3)
        self.assertEqual(result.sources[0].chunk_index, 1)
        self.assertEqual(result.sources[0].start_index, 120)
        self.assertIsNone(result.sources[0].score)
        self.assertEqual(models.retriever_calls, ["什么是 RAG？"])
        self.assertEqual(len(models.llm_calls), 1)
        self.assertEqual((document.page_content, document.metadata), snapshots)

        prompt_value = models.llm_calls[0]
        rendered = "\n".join(message.content for message in prompt_value.to_messages())
        self.assertIn("什么是 RAG？", rendered)
        self.assertIn("RAG 是检索增强生成", rendered)

    def test_dict_input_is_supported_without_mutating_input(self) -> None:
        models = RecordingModels([make_document("内容")])
        input_value = {"question": "问题", "extra": "keep"}
        snapshot = dict(input_value)
        chain = create_rag_chain(models.retriever, models.llm)

        result = chain.invoke(input_value)

        self.assertEqual(result.question, "问题")
        self.assertEqual(input_value, snapshot)

    def test_empty_retrieval_refuses_without_calling_llm(self) -> None:
        models = RecordingModels([])
        chain = create_rag_chain(models.retriever, models.llm)

        result = chain.invoke("没有答案的问题")

        self.assertEqual(result.answer, NO_CONTEXT_ANSWER)
        self.assertTrue(result.refused_due_to_no_context)
        self.assertEqual(result.sources, [])
        self.assertEqual(result.retrieved_documents, [])
        self.assertEqual(result.used_documents, [])
        self.assertEqual(result.retrieval_count, 0)
        self.assertEqual(models.llm_calls, [])

    def test_empty_question_fails_before_retriever(self) -> None:
        models = RecordingModels([make_document("内容")])
        chain = create_rag_chain(models.retriever, models.llm)

        for value in ("", "   ", {"question": "\n"}, {}, None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "question"):
                    chain.invoke(value)
        self.assertEqual(models.retriever_calls, [])
        self.assertEqual(models.llm_calls, [])

    def test_context_budget_omits_complete_later_chunks_and_sources_match(self) -> None:
        first = make_document("第一段内容。", "D:/knowledge/first.txt")
        second = make_document("第二段内容。", "D:/knowledge/second.txt")
        models = RecordingModels([first, second])
        one_context = format_context([first], max_context_chars=1000).text
        chain = create_rag_chain(
            models.retriever,
            models.llm,
            RagSettings(
                rag_max_context_chars=len(one_context),
                _env_file=None,
            ),
        )

        result = chain.invoke("问题")

        self.assertEqual(result.used_documents, [first])
        self.assertEqual(result.retrieved_documents, [first, second])
        self.assertEqual(result.sources[0].source_id, "S1")
        self.assertEqual(result.sources[0].source, "D:/knowledge/first.txt")
        self.assertEqual(len(result.sources), 1)

    def test_chain_does_not_create_embedding_or_chroma(self) -> None:
        models = RecordingModels([make_document("内容")])
        with patch("rag.embeddings.create_embedding_model") as embedding:
            with patch("rag.vectorstores.create_chroma_store") as chroma:
                create_rag_chain(models.retriever, models.llm)
        embedding.assert_not_called()
        chroma.assert_not_called()

    def test_score_aware_retrieval_result_preserves_score_in_source(self) -> None:
        document = make_document("带分数的检索内容。")
        retrieved = RetrievalResult(
            query="问题",
            items=[
                RetrievedDocument.from_document(
                    document,
                    score=0.12,
                    rank=1,
                )
            ],
            requested_k=1,
            returned_count=1,
            score_type="cosine_distance",
        )
        retriever = RunnableLambda(lambda question: retrieved)
        llm = RunnableLambda(
            lambda prompt_value: AIMessage(content="依据 [S1] 回答。")
        )

        result = create_rag_chain(retriever, llm).invoke("问题")

        self.assertEqual(result.sources[0].score, 0.12)
        self.assertEqual(result.sources[0].source_id, "S1")

    def test_context_budget_configuration_must_be_positive(self) -> None:
        with self.assertRaises(ValidationError):
            RagSettings(rag_max_context_chars=0, _env_file=None)
        with self.assertRaises(ValueError):
            format_context([make_document("内容")], max_context_chars=0)
        with self.assertRaises(ValueError):
            format_context([make_document("内容")], max_context_chars=True)

    def test_context_formatter_hides_path_handles_empty_and_repr_hides_content(self) -> None:
        document = Document(
            page_content="sensitive document body",
            metadata={"source": "D:\\private\\manual.pdf"},
        )
        metadata_snapshot = copy.deepcopy(document.metadata)

        formatted = format_context([document], max_context_chars=1000)
        empty = format_context([], max_context_chars=1000)

        self.assertIn("source: manual.pdf", formatted.text)
        self.assertNotIn("D:\\private", formatted.text)
        self.assertNotIn("page:", formatted.text)
        self.assertNotIn("chunk_index:", formatted.text)
        self.assertEqual(formatted.used_documents, [document])
        self.assertEqual(formatted.omitted_document_count, 0)
        self.assertEqual(document.metadata, metadata_snapshot)
        self.assertEqual(empty.text, "")
        self.assertEqual(empty.used_documents, [])
        self.assertNotIn("sensitive document body", repr(formatted))

    def test_invalid_llm_citation_is_removed_and_never_becomes_a_source(self) -> None:
        document = make_document("内容")
        retriever = RunnableLambda(lambda question: [document])
        llm = RunnableLambda(
            lambda prompt_value: AIMessage(content="有效 [S1]，无效 [S99]。")
        )

        result = create_rag_chain(retriever, llm).invoke("问题")

        self.assertIn("[S1]", result.answer)
        self.assertNotIn("[S99]", result.answer)
        self.assertEqual([source.source_id for source in result.sources], ["S1"])
        self.assertNotIn(document.page_content, repr(result))


if __name__ == "__main__":
    unittest.main()
