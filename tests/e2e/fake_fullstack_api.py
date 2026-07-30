"""Deterministic FastAPI fixture for browser fullstack acceptance.

This module uses the production API routers with local in-memory services.
It never reads an API key and never opens a model provider connection.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile

from langchain_core.documents import Document

from app.api.main import create_app
from rag.chains import RagResult, RagSource, RagStreamEvent
from rag.config.settings import ApiSettings, Settings
from rag.services import IngestionResult, IngestionStatus


TEMP_ROOT = Path("D:/Codex/Temp")
TEMP_ROOT.mkdir(parents=True, exist_ok=True)
configured_root = os.getenv("RAG_BROWSER_ACCEPTANCE_ROOT")
if configured_root:
    ACCEPTANCE_ROOT = Path(configured_root).resolve()
    UPLOAD_DIRECTORY = ACCEPTANCE_ROOT / "uploads"
    UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)
    _TEMP_DIRECTORY = None
else:
    _TEMP_DIRECTORY = tempfile.TemporaryDirectory(
        prefix="rag-fullstack-browser-",
        dir=TEMP_ROOT,
    )
    UPLOAD_DIRECTORY = Path(_TEMP_DIRECTORY.name)
QUERY_REQUESTS: list[dict] = []


class FakeVectorStore:
    collection_name = "rag_documents"
    embedding_dimension = 512

    def __init__(self) -> None:
        self.documents: list[Document] = []

    def count(self) -> int:
        return len(self.documents)

    def get_documents_by_filter(self, metadata_filter=None):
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

    def delete_by_filter(self, metadata_filter):
        matches = self.get_documents_by_filter(metadata_filter)
        self.documents = [
            document
            for document in self.documents
            if document not in matches
        ]
        return [
            f"fake-vector-{index}"
            for index, _ in enumerate(matches)
        ]

    def close(self) -> None:
        return None


class FakeIngestionService:
    def __init__(self, vector_store: FakeVectorStore) -> None:
        self.vector_store = vector_store

    def ingest_file(
        self,
        path,
        document_key,
        replace_existing,
        document_metadata=None,
    ) -> IngestionResult:
        source = Path(path).resolve()
        text = source.read_text(encoding="utf-8")
        metadata = {
            "source": str(source),
            "document_key": document_key,
            "file_type": file_type(source),
            **dict(document_metadata or {}),
        }
        if replace_existing:
            self.vector_store.delete_by_filter(
                {"document_key": document_key}
            )
        midpoint = max(1, len(text) // 2)
        pieces = [text[:midpoint], text[midpoint:]]
        chunks = [
            Document(
                page_content=piece,
                metadata={
                    **metadata,
                    "chunk_index": index,
                    "start_index": 0 if index == 0 else midpoint,
                },
            )
            for index, piece in enumerate(pieces)
            if piece
        ]
        self.vector_store.documents.extend(chunks)
        ids = [
            f"{document_key}-{index}"
            for index, _ in enumerate(chunks)
        ]
        return IngestionResult(
            file_path=str(source),
            document_key=document_key,
            loaded_document_count=1,
            accepted_document_count=1,
            rejected_documents=[],
            chunk_count=len(chunks),
            written_count=len(chunks),
            stale_deleted_count=0,
            ids=ids,
            status=IngestionStatus.SUCCESS.value,
        )


class FakeQueryService:
    def __init__(self, vector_store: FakeVectorStore) -> None:
        self.vector_store = vector_store

    def ask(self, question: str, *, history=()) -> RagResult:
        record_query(question, history)
        return make_result(question, self.vector_store)

    def stream(self, question: str, *, history=()):
        record_query(question, history)
        result = make_result(question, self.vector_store)
        if not result.refused_due_to_no_context:
            yield RagStreamEvent(
                type="token",
                content="根据当前知识库，",
            )
            yield RagStreamEvent(
                type="token",
                content=(
                    "这份文档用于验证上传、检索、来源和多轮追问闭环。[S1]"
                ),
            )
        yield RagStreamEvent(type="done", result=result)


@dataclass
class FakeRuntime:
    settings: Settings
    vector_store: FakeVectorStore
    ingestion_service: FakeIngestionService
    llm: object
    embedding_model: object

    def close(self) -> None:
        self.vector_store.close()


VECTOR_STORE = FakeVectorStore()
RUNTIME = FakeRuntime(
    settings=Settings(
        DEEPSEEK_API_KEY="sk-fake-browser-e2e-key",
        DEEPSEEK_MODEL="fake-browser-llm",
        MAX_UPLOAD_SIZE_MB=2,
        _env_file=None,
    ),
    vector_store=VECTOR_STORE,
    ingestion_service=FakeIngestionService(VECTOR_STORE),
    llm=object(),
    embedding_model=SimpleNamespace(
        model_name="BAAI/bge-small-zh-v1.5"
    ),
)


def query_factory(runtime, retrieval_mode, top_k):
    del retrieval_mode, top_k
    if runtime is not RUNTIME:
        raise RuntimeError("Unexpected browser fixture runtime.")
    return FakeQueryService(VECTOR_STORE)


app = create_app(
    runtime_factory=lambda: RUNTIME,
    query_service_factory=query_factory,
    upload_directory=UPLOAD_DIRECTORY,
    api_settings=ApiSettings(
        API_CORS_ORIGINS=os.getenv(
            "RAG_BROWSER_FRONTEND_URL",
            "http://127.0.0.1:5173,http://localhost:5173",
        ),
        _env_file=None,
    ),
)


@app.get("/api/__test__/state")
def test_state() -> dict:
    return {
        "query_requests": list(QUERY_REQUESTS),
        "document_count": len(
            {
                document.metadata.get("document_key")
                for document in VECTOR_STORE.documents
            }
        ),
        "chunk_count": VECTOR_STORE.count(),
    }


@app.post("/api/__test__/reset")
def test_reset() -> dict:
    reset_state()
    return {"success": True}


def reset_state() -> None:
    VECTOR_STORE.documents.clear()
    QUERY_REQUESTS.clear()
    for path in UPLOAD_DIRECTORY.iterdir():
        if path.is_file():
            path.unlink()


def record_query(question: str, history) -> None:
    QUERY_REQUESTS.append(
        {
            "question": question,
            "history": [
                {"role": turn.role, "content": turn.content}
                for turn in history
            ],
        }
    )


def make_result(
    question: str,
    vector_store: FakeVectorStore,
) -> RagResult:
    documents = vector_store.get_documents_by_filter()
    if not documents:
        return RagResult(
            question=question,
            answer="知识库中没有足够信息回答这个问题。",
            sources=[],
            retrieved_documents=[],
            used_documents=[],
            retrieval_count=0,
            refused_due_to_no_context=True,
        )
    document = documents[0]
    turn_number = len(QUERY_REQUESTS)
    evidence_document = Document(
        page_content=f"第 {turn_number} 轮证据片段：{document.page_content}",
        metadata=dict(document.metadata),
    )
    source = RagSource(
        source_id="S1",
        source=str(document.metadata.get("source")),
        document_key=str(document.metadata.get("document_key")),
        page=None,
        chunk_index=int(document.metadata.get("chunk_index", 0)),
        start_index=int(document.metadata.get("start_index", 0)),
        score=0.12,
    )
    return RagResult(
        question=question,
        answer=(
            "根据当前知识库，这份文档用于验证上传、检索、来源和"
            f"多轮追问闭环；这是第 {turn_number} 轮回答。[S1]"
        ),
        sources=[source],
        retrieved_documents=[evidence_document],
        used_documents=[evidence_document],
        retrieval_count=1,
        refused_due_to_no_context=False,
    )


def file_type(path: Path) -> str:
    return {
        ".md": "markdown",
        ".markdown": "markdown",
        ".pdf": "pdf",
        ".txt": "txt",
    }.get(path.suffix.lower(), "unknown")
