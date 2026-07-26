# FastAPI Application Layer Implementation Plan

**Goal:** Add a tested FastAPI boundary that reuses the existing stateless RAG
services and preserves Streamlit behavior.

**Architecture:** FastAPI lifespan owns one `AppRuntime`; routers depend on
central API services and serialize only dedicated Pydantic schemas. Core
document lifecycle and native LLM streaming live below the router layer.

**Tech stack:** Python 3.10.11, FastAPI, Starlette SSE `StreamingResponse`,
Pydantic v2, LangChain 0.3, Chroma 0.5, unittest/TestClient.

## Tasks

1. Add failing tests for API settings, document metadata propagation,
   document listing/deletion, and native RagChain streaming.
2. Add failing TestClient coverage for health, public config, upload/list/delete,
   non-streaming chat, SSE success/refusal/error, and safe validation errors.
3. Extend Settings with explicit CORS configuration and API request bounds.
4. Add Chroma read APIs and a core `DocumentService` with compatibility
   derivation and upload-root deletion safeguards.
5. Add optional lifecycle metadata to `IngestionService` without changing the
   existing Streamlit call contract.
6. Add score-aware request Retriever creation and native stream events to
   RagChain/QueryService.
7. Implement API schemas, dependencies, exception handlers, application
   service, routers, lifespan, and CORS.
8. Add explicit FastAPI/uvicorn/multipart dependencies, `.env.example`, README,
   architecture, security, troubleshooting, and changelog updates.
9. Run focused tests after each implementation slice, then compileall, all
   unit/integration/E2E/API tests, pip check, offline health, fake smoke,
   release check, secret scan, and `git diff --check`.
10. Review the complete diff, commit as `feat: add FastAPI application layer`,
    and confirm the branch is clean without pushing.
