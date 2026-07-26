"""Runtime health endpoint without external LLM calls."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse


router = APIRouter()


@router.get("/health")
def health(request: Request) -> JSONResponse:
    services = getattr(request.app.state, "api_services", None)
    if services is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "embedding": {"status": "unavailable"},
                "vector_store": {"status": "unavailable"},
                "llm": {"status": "unavailable"},
            },
        )

    runtime = services.runtime
    try:
        logical_documents = services.documents.list_documents()
        chunk_count = runtime.vector_store.count()
        payload = {
            "status": "ok",
            "embedding": {
                "status": "ready",
                "model": runtime.settings.embedding_model_name,
                "dimension": runtime.vector_store.embedding_dimension,
            },
            "vector_store": {
                "status": "ready",
                "collection": runtime.vector_store.collection_name,
                "document_count": len(logical_documents),
                "chunk_count": chunk_count,
            },
            "llm": {
                "status": "configured",
                "model": runtime.settings.deepseek_model,
            },
        }
        return JSONResponse(status_code=200, content=payload)
    except Exception:
        return JSONResponse(
            status_code=503,
            content={
                "status": "degraded",
                "embedding": {
                    "status": "ready",
                    "model": runtime.settings.embedding_model_name,
                    "dimension": getattr(
                        runtime.vector_store,
                        "embedding_dimension",
                        None,
                    ),
                },
                "vector_store": {"status": "unavailable"},
                "llm": {
                    "status": "configured",
                    "model": runtime.settings.deepseek_model,
                },
            },
        )
