# FastAPI Application Layer Design

## Scope

Add an independent FastAPI boundary while preserving the existing Streamlit
application and all core RAG infrastructure. This phase does not add a React
client, hybrid retrieval, reranking, OCR, memory, or agent orchestration.

## Architecture

```text
FastAPI routers
  -> API schemas / exception mapping / dependency providers
  -> API document application service
  -> IngestionService / DocumentService / QueryService
  -> RagChain / Retriever / ChromaStore / BGE / DeepSeek
```

`app.runtime.create_app_runtime()` remains the single infrastructure factory.
FastAPI owns a separate runtime instance through its lifespan and does not use
Streamlit's cached UI runtime. Request-specific retrieval mode and `top_k`
create lightweight Retriever and QueryService objects while reusing the same
Embedding model, Chroma store, LLM, and validated Settings.

## Documents

`DocumentService` groups persisted Chunk metadata into logical documents and
provides path-safe deletion. Old indexes without the new lifecycle metadata
derive compatible values from `document_key`, Loader metadata, and safe upload
file timestamps.

Uploads continue through the existing secure filename and persistence helpers,
then call `IngestionService`. New lifecycle metadata is attached before Chroma
write. A rejected or failed replacement removes only the newly saved file and
preserves the old vectors; a successful replacement removes obsolete physical
upload versions only when they resolve below the upload root.

## Query and streaming

Non-streaming requests use `QueryService.ask()` and serialize `RagResult`
through an explicit allowlist. Similarity mode uses scored Chroma retrieval so
the configured maximum cosine distance is retained and exposed accurately.
MMR keeps the existing no-score behavior.

Streaming is added to `RagChain` and `QueryService`. Retrieval and Context
formatting are shared with the non-streaming path. Empty Context yields the
existing refusal without calling the LLM. Otherwise, provider chunks from
`llm.stream()` become JSON-encoded SSE `token` events. The final `RagResult`
drives `sources` and `done`; exceptions become redacted `error` events.

## Safety

- API responses never expose API keys, complete settings, absolute server
  paths, raw metadata dictionaries, stack traces, prompts, or authorization
  headers.
- CORS origins are an explicit environment-controlled list. Credentials cannot
  be combined with a wildcard origin.
- Document keys are restricted to one safe filename below `uploads/`.
- Health checks inspect initialized resources without making a DeepSeek call.
- Application logs record operation and exception types, not document bodies.
