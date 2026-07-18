"""End-to-end Streamlit workflow with temporary Chroma and deterministic fakes."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

from app import streamlit_app
from app import runtime as runtime_module
from app.runtime import AppRuntime
from rag.config.settings import (
    RagSettings,
    RetrieverSettings,
    Settings,
    TextSplitterSettings,
    VectorStoreSettings,
)
from rag.retrievers import create_retriever
from rag.services import IngestionService, QueryService
from rag.vectorstores import create_chroma_store


def temporary_directory():
    preferred_parent = Path("D:/Codex/Temp")
    if preferred_parent.is_dir():
        return tempfile.TemporaryDirectory(dir=preferred_parent)
    return tempfile.TemporaryDirectory()


class E2ETokenizer:
    def __call__(self, text: str, **kwargs) -> dict[str, list[int]]:
        del kwargs
        return {"input_ids": list(range(len(text) + 2))}


class E2EClient:
    tokenizer = E2ETokenizer()
    max_seq_length = 4096


class E2EEmbeddings(Embeddings):
    model_name = "e2e-deterministic-embedding"
    client = E2EClient()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    @staticmethod
    def _embed(text: str) -> list[float]:
        normalized = text.casefold()
        if "python" in normalized:
            return [1.0, 0.0, 0.0]
        if "java" in normalized:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


class E2EUpload:
    def __init__(self, name: str, content: bytes) -> None:
        self.name = name
        self.type = "text/plain"
        self.size = len(content)
        self._content = content

    def getvalue(self) -> bytes:
        return self._content


def make_runtime(chroma_directory: str) -> AppRuntime:
    embedding = E2EEmbeddings()
    settings = Settings(
        DEEPSEEK_API_KEY="sk-e2e-test-secret",
        EMBEDDING_PROVIDER="fake",
        EMBEDDING_MODEL_NAME=embedding.model_name,
        CHROMA_PERSIST_DIRECTORY=chroma_directory,
        CHROMA_COLLECTION_NAME="e2e-workflow",
        RETRIEVER_SEARCH_TYPE="similarity",
        RETRIEVER_TOP_K=2,
        RETRIEVER_MAX_DISTANCE=0.35,
        TEXT_SPLITTER_CHUNK_SIZE=450,
        TEXT_SPLITTER_CHUNK_OVERLAP=80,
        MAX_UPLOAD_SIZE_MB=1,
        _env_file=None,
    )
    store = create_chroma_store(embedding, settings)
    retriever = create_retriever(store, settings)
    llm = RunnableLambda(lambda prompt: AIMessage(content="根据知识库资料回答 [S1]"))
    ingestion = IngestionService(
        embedding_model=embedding,
        vector_store=store,
        settings=settings,
    )
    query = QueryService(
        retriever=retriever,
        llm=llm,
        settings=settings,
    )
    return AppRuntime(
        settings=settings,
        embedding_model=embedding,
        vector_store=store,
        retriever=retriever,
        llm=llm,
        ingestion_service=ingestion,
        query_service=query,
    )


class RagWebWorkflowE2ETests(unittest.TestCase):
    def test_upload_query_refusal_update_and_clear_workflow(self) -> None:
        with temporary_directory() as chroma_directory, temporary_directory() as upload_directory:
            runtime = make_runtime(chroma_directory)
            uploads = [
                E2EUpload(
                    "manual.txt",
                    "Python 是一种编程语言，可用于软件开发。".encode("utf-8"),
                )
            ]
            original_ingest = runtime_module.ingest_uploaded_file

            def save_to_temp_uploads(runtime_arg, uploaded_file):
                return original_ingest(
                    runtime_arg,
                    uploaded_file,
                    upload_directory=upload_directory,
                )

            try:
                with (
                    patch("app.runtime.get_app_runtime", return_value=runtime),
                    patch("app.runtime.ingest_uploaded_file", side_effect=save_to_temp_uploads),
                    patch("streamlit.file_uploader", side_effect=lambda *args, **kwargs: uploads),
                ):
                    app_test = AppTest.from_file(
                        str(Path(streamlit_app.__file__).resolve()),
                        default_timeout=10,
                    ).run()
                    self.assertEqual(list(app_test.exception), [])

                    import_button = next(
                        button for button in app_test.button if button.label == "导入知识库"
                    )
                    import_button.click().run()
                    self.assertEqual(list(app_test.exception), [])
                    self.assertTrue(
                        any("成功写入" in item.value for item in app_test.success)
                    )
                    self.assertEqual(runtime.vector_store.count(), 1)

                    app_test.chat_input[0].set_value("Python 是什么？").run()
                    rendered = _rendered_text(app_test)
                    self.assertIn("根据知识库资料回答", rendered)
                    self.assertIn("manual.txt", rendered)
                    self.assertNotIn(str(Path(upload_directory).resolve()), rendered)
                    self.assertNotIn("sk-e2e-test-secret", rendered)
                    self.assertGreaterEqual(len(app_test.expander), 1)

                    count_before_clear = runtime.vector_store.count()
                    clear_button = next(
                        button for button in app_test.button if button.label == "清空页面对话"
                    )
                    clear_button.click().run()
                    self.assertEqual(runtime.vector_store.count(), count_before_clear)
                    self.assertEqual(len(app_test.chat_message), 0)

                    uploads[0] = E2EUpload(
                        "manual.txt",
                        "Java 是一种面向对象的编程语言，常用于企业应用开发。".encode("utf-8"),
                    )
                    import_button = next(
                        button for button in app_test.button if button.label == "导入知识库"
                    )
                    import_button.click().run()
                    self.assertEqual(runtime.vector_store.count(), 1)
                    updated_content = runtime.vector_store.similarity_search(
                        "Java 能做什么？",
                        k=1,
                    )[0].page_content
                    self.assertIn("Java", updated_content)

                    app_test.chat_input[0].set_value("量子计算的秘密是什么？").run()
                    self.assertTrue(
                        any("没有足够信息" in item.value for item in app_test.warning)
                    )
            finally:
                runtime.close()


def _rendered_text(app_test: AppTest) -> str:
    values: list[str] = []
    for element_name in ("markdown", "caption", "success", "warning", "error", "info", "text"):
        for element in getattr(app_test, element_name):
            value = getattr(element, "value", None)
            if value is not None:
                values.append(str(value))
    return "\n".join(values)


if __name__ == "__main__":
    unittest.main()
