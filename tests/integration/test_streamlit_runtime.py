"""Integration tests for cached Streamlit runtime without real models or APIs."""

import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

from app import streamlit_app
from app.runtime import (
    AppRuntime,
    ask_runtime,
    create_app_runtime,
    get_app_runtime,
    ingest_uploaded_file,
)
from rag.chains import RagResult
from rag.config.settings import Settings
from rag.services import IngestionResult, IngestionStatus


class FakeUpload:
    def __init__(self, name: str, content: bytes) -> None:
        self.name = name
        self.type = "text/plain"
        self.size = len(content)
        self._content = content

    def getvalue(self) -> bytes:
        return self._content


class FakeVectorStore:
    def __init__(self) -> None:
        self.closed = False

    def add_validated_documents(self, documents):
        raise AssertionError("The runtime construction test must not ingest.")

    def get_ids_by_filter(self, metadata_filter):
        return []

    def delete(self, ids):
        return None

    def close(self) -> None:
        self.closed = True


class FakeIngestionService:
    def __init__(self) -> None:
        self.calls: list[tuple[Path, str, bool]] = []

    def ingest_file(self, path, document_key, replace_existing):
        resolved = Path(path).resolve()
        self.calls.append((resolved, document_key, replace_existing))
        return IngestionResult(
            file_path=str(resolved),
            document_key=document_key,
            loaded_document_count=1,
            accepted_document_count=1,
            rejected_documents=[],
            chunk_count=1,
            written_count=1,
            stale_deleted_count=0,
            ids=["fake-id"],
            status=IngestionStatus.SUCCESS.value,
        )


class FakeQueryService:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def ask(self, question: str) -> RagResult:
        self.calls.append(question)
        document = Document(
            page_content="Python knowledge",
            metadata={"source": "knowledge.txt", "chunk_index": 0},
        )
        return RagResult(
            question=question,
            answer="Python answer",
            sources=[],
            retrieved_documents=[document],
            used_documents=[document],
            retrieval_count=1,
            refused_due_to_no_context=False,
        )


def make_settings() -> Settings:
    return Settings(
        DEEPSEEK_API_KEY="sk-runtime-test-key",
        DEEPSEEK_MODEL="deepseek-test-model",
        EMBEDDING_MODEL_NAME="fake-embedding",
        MAX_UPLOAD_SIZE_MB=1,
        _env_file=None,
    )


class StreamlitRuntimeIntegrationTests(unittest.TestCase):
    def tearDown(self) -> None:
        get_app_runtime.clear()

    def test_runtime_builds_services_with_reused_dependencies(self) -> None:
        settings = make_settings()
        embedding_model = object()
        vector_store = FakeVectorStore()
        retriever = RunnableLambda(lambda question: [])
        llm = RunnableLambda(lambda prompt: AIMessage(content="unused"))

        with (
            patch("app.runtime.create_embedding_model", return_value=embedding_model) as embedding_factory,
            patch("app.runtime.create_chroma_store", return_value=vector_store) as chroma_factory,
            patch("app.runtime.create_retriever", return_value=retriever) as retriever_factory,
            patch("app.runtime.create_deepseek_llm", return_value=llm) as llm_factory,
        ):
            runtime = create_app_runtime(settings)

        embedding_factory.assert_called_once_with(settings)
        chroma_factory.assert_called_once_with(embedding_model, settings)
        retriever_factory.assert_called_once_with(vector_store, settings)
        llm_factory.assert_called_once_with(settings)
        self.assertIs(runtime.ingestion_service.embedding_model, embedding_model)
        self.assertIs(runtime.ingestion_service.vector_store, vector_store)
        self.assertIs(runtime.retriever, retriever)
        self.assertIs(runtime.llm, llm)
        runtime.close()
        self.assertTrue(vector_store.closed)

    def test_cached_runtime_creates_expensive_resources_once(self) -> None:
        settings = make_settings()
        embedding_model = object()
        vector_store = FakeVectorStore()
        retriever = RunnableLambda(lambda question: [])
        llm = RunnableLambda(lambda prompt: AIMessage(content="unused"))
        get_app_runtime.clear()
        with (
            patch("app.runtime.get_settings", return_value=settings) as settings_factory,
            patch("app.runtime.create_embedding_model", return_value=embedding_model) as embedding_factory,
            patch("app.runtime.create_chroma_store", return_value=vector_store) as chroma_factory,
            patch("app.runtime.create_retriever", return_value=retriever),
            patch("app.runtime.create_deepseek_llm", return_value=llm),
        ):
            first = get_app_runtime()
            second = get_app_runtime()

        self.assertIs(first, second)
        settings_factory.assert_called_once_with()
        embedding_factory.assert_called_once_with(settings)
        chroma_factory.assert_called_once_with(embedding_model, settings)

    def test_uploads_use_stable_key_unique_paths_and_ingestion_service(self) -> None:
        ingestion_service = FakeIngestionService()
        query_service = FakeQueryService()
        runtime = AppRuntime(
            settings=make_settings(),
            embedding_model=object(),
            vector_store=FakeVectorStore(),
            retriever=object(),
            llm=object(),
            ingestion_service=ingestion_service,
            query_service=query_service,
        )
        with tempfile.TemporaryDirectory() as upload_directory:
            first = ingest_uploaded_file(
                runtime,
                FakeUpload("Product Manual.TXT", b"first version"),
                upload_directory=upload_directory,
            )
            second = ingest_uploaded_file(
                runtime,
                FakeUpload("Product Manual.TXT", b"second version"),
                upload_directory=upload_directory,
            )

            self.assertEqual(first.upload.document_key, second.upload.document_key)
            self.assertEqual(first.upload.document_key, "uploads/product-manual.txt")
            self.assertNotEqual(first.upload.path, second.upload.path)
            self.assertTrue(first.upload.path.is_file())
            self.assertTrue(second.upload.path.is_file())
            self.assertEqual(len(ingestion_service.calls), 2)
            self.assertTrue(all(call[2] for call in ingestion_service.calls))
            self.assertTrue(
                all(call[0].parent == Path(upload_directory).resolve() for call in ingestion_service.calls)
            )

    def test_question_delegates_to_query_service_without_history(self) -> None:
        query_service = FakeQueryService()
        runtime = AppRuntime(
            settings=make_settings(),
            embedding_model=object(),
            vector_store=FakeVectorStore(),
            retriever=object(),
            llm=object(),
            ingestion_service=FakeIngestionService(),
            query_service=query_service,
        )

        result = ask_runtime(runtime, "Python 能做什么？")

        self.assertEqual(query_service.calls, ["Python 能做什么？"])
        self.assertEqual(result.answer, "Python answer")

    def test_streamlit_page_does_not_create_infrastructure_directly(self) -> None:
        source = inspect.getsource(streamlit_app)
        for forbidden_name in (
            "create_embedding_model",
            "create_chroma_store",
            "create_retriever",
            "create_deepseek_llm",
        ):
            with self.subTest(forbidden_name=forbidden_name):
                self.assertNotIn(forbidden_name, source)

    def test_streamlit_page_smoke_with_fake_runtime(self) -> None:
        runtime = AppRuntime(
            settings=make_settings(),
            embedding_model=object(),
            vector_store=FakeVectorStore(),
            retriever=object(),
            llm=object(),
            ingestion_service=FakeIngestionService(),
            query_service=FakeQueryService(),
        )
        with patch("app.runtime.get_app_runtime", return_value=runtime):
            app_test = AppTest.from_file(
                str(Path(streamlit_app.__file__).resolve()),
                default_timeout=10,
            ).run()

        self.assertEqual(list(app_test.exception), [])
        self.assertEqual(
            [tab.label for tab in app_test.tabs],
            ["导入知识", "知识问答"],
        )
        self.assertIn(
            "导入知识文档",
            [subheader.value for subheader in app_test.subheader],
        )


if __name__ == "__main__":
    unittest.main()
