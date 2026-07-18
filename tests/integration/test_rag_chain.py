"""RAG Chain integration tests with temporary Chroma and fake models."""

import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag.chains import NO_CONTEXT_ANSWER, create_rag_chain
from rag.config.settings import RagSettings, VectorStoreSettings
from rag.llms.deepseek import create_deepseek_llm
from rag.retrievers import create_retriever
from rag.vectorstores import create_chroma_store


RUN_RAG_INTEGRATION_TESTS = os.getenv("RUN_RAG_INTEGRATION_TESTS") == "1"


def temporary_directory():
    preferred_parent = Path("D:/Codex/Temp")
    if preferred_parent.is_dir():
        return tempfile.TemporaryDirectory(dir=preferred_parent)
    return tempfile.TemporaryDirectory()


class CharacterTokenizer:
    def __call__(self, text: str, **kwargs) -> dict[str, list[int]]:
        del kwargs
        return {"input_ids": list(range(len(text) + 2))}


class FakeSentenceTransformerClient:
    tokenizer = CharacterTokenizer()
    max_seq_length = 4096


class TopicEmbeddings(Embeddings):
    model_name = "rag-chain-deterministic-embedding"
    client = FakeSentenceTransformerClient()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    @staticmethod
    def _embed(text: str) -> list[float]:
        normalized = text.lower()
        if "python" in normalized:
            vector = [1.0, 0.0, 0.0]
        elif "rag" in normalized or "检索" in normalized:
            vector = [0.7, 0.7, 0.0]
        elif "水果" in normalized or "fruit" in normalized:
            vector = [0.0, 0.0, 1.0]
        else:
            vector = [0.0, 1.0, 0.0]
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector]


def make_documents() -> list[Document]:
    return [
        Document(
            page_content="Python 是一种编程语言，可以用于软件开发。",
            metadata={
                "source": "D:/knowledge/python.txt",
                "file_type": "txt",
                "page": 0,
                "chunk_index": 0,
                "start_index": 0,
            },
        ),
        Document(
            page_content="RAG 会检索相关文档，再把上下文交给语言模型。",
            metadata={
                "source": "D:/knowledge/rag.md",
                "file_type": "md",
                "page": 1,
                "chunk_index": 0,
                "start_index": 0,
            },
        ),
        Document(
            page_content="苹果和香蕉是常见水果。",
            metadata={
                "source": "D:/knowledge/fruit.txt",
                "file_type": "txt",
                "page": 2,
                "chunk_index": 0,
                "start_index": 0,
            },
        ),
    ]


class RecordingFakeChatModel:
    def __init__(self) -> None:
        self.calls: list[object] = []
        self.runnable = RunnableLambda(self._invoke)

    def _invoke(self, prompt_value: object) -> AIMessage:
        self.calls.append(prompt_value)
        return AIMessage(content="依据 [S1]，Python 是一种编程语言。")


class RagChainIntegrationTests(unittest.TestCase):
    def _settings(self) -> VectorStoreSettings:
        with patch.dict(
            os.environ,
            {
                "EMBEDDING_PROVIDER": "fake",
                "EMBEDDING_MODEL_NAME": TopicEmbeddings.model_name,
            },
            clear=False,
        ):
            return VectorStoreSettings(_env_file=None)

    def test_temp_chroma_retriever_prompt_fake_llm_and_reload(self) -> None:
        embedding = TopicEmbeddings()
        embedding_settings = self._settings()
        chat_model = RecordingFakeChatModel()

        with temporary_directory() as directory:
            collection_name = "rag-step8-chain"
            store = create_chroma_store(
                embedding,
                embedding_settings,
                persist_directory=directory,
                collection_name=collection_name,
            )
            store.add_validated_documents(make_documents())
            try:
                retriever = create_retriever(store, top_k=2)
                chain = create_rag_chain(
                    retriever,
                    chat_model.runnable,
                    RagSettings(rag_max_context_chars=12000, _env_file=None),
                )
                result = chain.invoke("Python 能做什么？")

                self.assertFalse(result.refused_due_to_no_context)
                self.assertTrue(result.answer)
                self.assertEqual(result.retrieval_count, 2)
                self.assertEqual(result.sources[0].source_id, "S1")
                self.assertEqual(
                    result.sources[0].source,
                    "D:/knowledge/python.txt",
                )
                self.assertEqual(len(result.sources), len(result.used_documents))
                self.assertEqual(len(chat_model.calls), 1)
                rendered = "\n".join(
                    message.content
                    for message in chat_model.calls[0].to_messages()
                )
                self.assertIn("Python 是一种编程语言", rendered)
                self.assertNotIn("D:/knowledge", rendered)
            finally:
                store.close()

            reloaded = create_chroma_store(
                embedding,
                embedding_settings,
                persist_directory=directory,
                collection_name=collection_name,
            )
            try:
                reloaded_retriever = create_retriever(reloaded, top_k=2)
                reloaded_chain = create_rag_chain(
                    reloaded_retriever,
                    chat_model.runnable,
                )
                result = reloaded_chain.invoke({"question": "Python 能做什么？"})
                self.assertTrue(result.answer)
                self.assertFalse(result.refused_due_to_no_context)
            finally:
                reloaded.close()

    def test_empty_collection_refuses_and_does_not_call_fake_llm(self) -> None:
        embedding = TopicEmbeddings()
        chat_model = RecordingFakeChatModel()
        with temporary_directory() as directory:
            store = create_chroma_store(
                embedding,
                self._settings(),
                persist_directory=directory,
                collection_name="rag-step8-empty",
            )
            try:
                chain = create_rag_chain(
                    create_retriever(store),
                    chat_model.runnable,
                )
                result = chain.invoke("没有相关内容的问题")
            finally:
                store.close()

        self.assertEqual(result.answer, NO_CONTEXT_ANSWER)
        self.assertTrue(result.refused_due_to_no_context)
        self.assertEqual(result.sources, [])
        self.assertEqual(result.retrieved_documents, [])
        self.assertEqual(result.used_documents, [])
        self.assertEqual(chat_model.calls, [])

    def test_context_budget_keeps_only_complete_chunks(self) -> None:
        embedding = TopicEmbeddings()
        chat_model = RecordingFakeChatModel()
        with temporary_directory() as directory:
            store = create_chroma_store(
                embedding,
                self._settings(),
                persist_directory=directory,
                collection_name="rag-step8-budget",
            )
            try:
                documents = make_documents()
                store.add_validated_documents(documents)
                retriever = create_retriever(store, top_k=3)
                first_block_length = len(
                    "[S1]\nsource: python.txt\npage: 0\nchunk_index: 0\n"
                    "content:\nPython 是一种编程语言，可以用于软件开发。"
                )
                chain = create_rag_chain(
                    retriever,
                    chat_model.runnable,
                    RagSettings(
                        rag_max_context_chars=first_block_length,
                        _env_file=None,
                    ),
                )
                result = chain.invoke("Python 能做什么？")
            finally:
                store.close()

        self.assertEqual(len(result.used_documents), 1)
        self.assertEqual(len(result.sources), 1)
        self.assertEqual(result.sources[0].source_id, "S1")


@unittest.skipUnless(
    RUN_RAG_INTEGRATION_TESTS,
    "Set RUN_RAG_INTEGRATION_TESTS=1 to call the real DeepSeek API.",
)
class RealDeepSeekRagSmokeTests(unittest.TestCase):
    def test_real_deepseek_returns_nonempty_grounded_result(self) -> None:
        document = Document(
            page_content="RAG 是检索增强生成：先检索外部知识，再让模型依据上下文回答。",
            metadata={
                "source": "smoke-rag.txt",
                "page": 0,
                "chunk_index": 0,
                "start_index": 0,
            },
        )
        retriever = RunnableLambda(lambda question: [document])
        chain = create_rag_chain(retriever, create_deepseek_llm())

        result = chain.invoke("根据资料，什么是 RAG？")

        self.assertTrue(result.answer.strip())
        self.assertFalse(result.refused_due_to_no_context)
        self.assertEqual(len(result.sources), 1)
        self.assertEqual(result.sources[0].source, "smoke-rag.txt")


if __name__ == "__main__":
    unittest.main()
