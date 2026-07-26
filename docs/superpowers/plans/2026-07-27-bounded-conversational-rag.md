# Bounded Conversational RAG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add bounded, non-persistent multi-turn context to the FastAPI RAG API and turn the React prototype into a real page-session chat client with native POST SSE streaming, per-answer evidence snapshots, abort support, and safe `sessionStorage` recovery.

**Architecture:** The browser owns the current conversation and sends at most six completed user/assistant history messages with every request. FastAPI remains stateless: one shared `ConversationContextualizer` decides whether a follow-up needs rewriting, uses an injected rewrite model only when needed, and passes the resulting retrieval question into the existing `QueryService`/`RagChain`; the original question remains the answer question. Historical assistant text is untrusted intent context, never retrieval evidence, and all displayed sources come only from the current retrieval result.

**Tech Stack:** Python 3.10.11, FastAPI, Pydantic Settings, LangChain LCEL, React 19, TypeScript, Vite, Tailwind CSS 4, Vitest, React Testing Library, POST SSE over `fetch` + `ReadableStream`.

## Global Constraints

- Keep the existing splitter, BGE embedding, Chroma collection, retriever modes, RAG provenance, and Streamlit positioning unchanged.
- Do not add SQLite, conversation tables, login, multi-user support, session search, Hybrid Search, Reranker, OCR, Agent, or Figma work.
- `CHAT_HISTORY_MAX_MESSAGES` defaults to `6`; only `user` and `assistant` roles are accepted.
- Both `question` and history content must be non-empty after trimming; unknown request fields must return HTTP 422.
- History is untrusted and is used only to resolve conversational intent; final facts and sources must come from the current retrieval Context.
- Contextualization failure falls back to the original question without exposing stack traces.
- Non-streaming and streaming paths must use the same validation, contextualization, retrieval question, refusal rules, and source construction.
- Automated tests must use fake LLMs and must not call DeepSeek.
- The browser sends only the most recent six completed user/assistant messages and excludes source bodies, metadata, errors, system messages, and in-progress output.
- `sessionStorage` stores completed/stopped conversation UI state only and safely clears incompatible or corrupted data.

---

### Task 1: History settings and strict public request schema

**Files:**
- Modify: `src/rag/config/settings.py`
- Modify: `.env.example`
- Modify: `app/api/schemas/chat.py`
- Modify: `app/api/schemas/__init__.py`
- Test: `tests/unit/test_api_settings.py`
- Test: `tests/api/test_api.py`

**Interfaces:**
- Produces: `ChatHistoryMessage(role: Literal["user", "assistant"], content: str)`
- Produces: `ChatRequest.history: list[ChatHistoryMessage]`
- Produces: `settings.chat_history_max_messages`, `settings.chat_history_max_chars`, and `settings.chat_history_contextualization_enabled`

- [ ] **Step 1: Write failing settings and schema tests**

  Add tests proving environment overrides work, six valid messages pass, seven messages fail, empty content fails, total character overflow fails, system/tool roles fail, and unknown top-level/history fields fail with 422.

- [ ] **Step 2: Run focused tests and verify RED**

  Run:

  ```powershell
  .venv\Scripts\python.exe -m pytest tests/unit/test_api_settings.py tests/api/test_api.py -q
  ```

  Expected: failures because the settings and strict history models do not exist.

- [ ] **Step 3: Implement minimal settings and schema validation**

  Use Pydantic `ConfigDict(extra="forbid")`, strip content validators, list length validation against the configured public default, and a model-level total-character validator. Keep request validation deterministic and independent of external services.

- [ ] **Step 4: Run focused tests and verify GREEN**

  Run the same focused command and expect all selected tests to pass.

### Task 2: Centralized contextualization and shared query preparation

**Files:**
- Create: `src/rag/conversations/models.py`
- Create: `src/rag/conversations/contextualizer.py`
- Create: `src/rag/conversations/__init__.py`
- Modify: `src/rag/services/query_service.py`
- Modify: `src/rag/chains/rag_chain.py`
- Modify: `src/rag/chains/models.py`
- Test: `tests/unit/test_conversation_contextualizer.py`
- Test: `tests/unit/test_query_service.py`
- Test: `tests/unit/test_streaming_query.py`

**Interfaces:**
- Produces: `ConversationTurn(role: Literal["user", "assistant"], content: str)`
- Produces: `ContextualizedQuestion(original_question, retrieval_question, contextualization_used)`
- Produces: `ConversationContextualizer.contextualize(question, history) -> ContextualizedQuestion`
- Extends: `QueryService.ask(question, history=())`
- Extends: `QueryService.stream(question, history=())`
- Extends: `RagChain.invoke({"question": original, "retrieval_question": rewritten})`

- [ ] **Step 1: Write failing contextualizer and service tests**

  Cover no history, complete standalone questions, centralized follow-up detection, “它有什么限制”, “继续解释”, malicious history prompt isolation, rewrite failure fallback, and identical retrieval questions for `ask` and `stream`.

- [ ] **Step 2: Run focused tests and verify RED**

  ```powershell
  .venv\Scripts\python.exe -m pytest tests/unit/test_conversation_contextualizer.py tests/unit/test_query_service.py tests/unit/test_streaming_query.py -q
  ```

- [ ] **Step 3: Implement contextualizer and input separation**

  Put follow-up heuristics in one immutable matcher. Build a dedicated system/human rewrite prompt that treats history as untrusted data and requests only a standalone query. Preserve `original_question` for the answer prompt while using `retrieval_question` only for Retriever calls. Catch rewrite errors, log exception type without content, and fall back.

- [ ] **Step 4: Keep answer grounding unchanged**

  The final RAG prompt receives the original current question and current retrieved document Context only. Do not place assistant history in `context` or `used_documents`; current `RagResult.sources` remains generated solely from current retrieval.

- [ ] **Step 5: Run focused tests and verify GREEN**

  Run the same focused command and require zero failures.

### Task 3: FastAPI parity for non-streaming and SSE

**Files:**
- Modify: `app/api/dependencies.py`
- Modify: `app/api/routers/chat.py`
- Modify: `app/api/serialization.py` only if internal query metadata needs allowlisted handling
- Test: `tests/api/test_api.py`
- Test: `tests/unit/test_api_dependencies.py`

**Interfaces:**
- Consumes: validated `ChatRequest.history`
- Consumes: `ConversationContextualizer`
- Produces: both endpoints delegating to the same history conversion and QueryService behavior

- [ ] **Step 1: Write failing API parity tests**

  Prove both endpoints pass the same bounded turns to their QueryService, use the same retrieval question, reject malformed histories, safely surface contextualizer failure fallback, refuse without calling the final answer LLM, and never reuse prior sources.

- [ ] **Step 2: Run API tests and verify RED**

  ```powershell
  .venv\Scripts\python.exe -m pytest tests/api/test_api.py tests/unit/test_api_dependencies.py -q
  ```

- [ ] **Step 3: Implement shared conversion and dependency injection**

  Construct one contextualizer from the existing injected LLM/runtime, pass it into request-scoped QueryService creation, and keep Router code limited to schema conversion, option resolution, service delegation, serialization, and SSE formatting.

- [ ] **Step 4: Run API tests and verify GREEN**

  Run the same command and require zero failures.

### Task 4: Frontend protocol utilities with RED/GREEN tests

**Files:**
- Create: `frontend/src/chat/types.ts`
- Create: `frontend/src/chat/history.ts`
- Create: `frontend/src/chat/sse.ts`
- Create: `frontend/src/chat/storage.ts`
- Create: `frontend/src/chat/client.ts`
- Test: `frontend/src/chat/history.test.ts`
- Test: `frontend/src/chat/sse.test.ts`
- Test: `frontend/src/chat/storage.test.ts`

**Interfaces:**
- Produces: discriminated `ChatMessage` user/assistant types with per-assistant `sources`, `refused`, `elapsedMs`, and status
- Produces: `buildRequestHistory(messages, currentUserMessageId)`
- Produces: chunk-boundary-safe `SseParser.push(text)` and `finish()`
- Produces: versioned `loadSession()`, `saveSession()`, `clearSession()`
- Produces: `streamChat(request, handlers, signal)`

- [ ] **Step 1: Write failing pure utility tests**

  Cover split SSE events, multiple events per network chunk, safe JSON failure, last-six completed messages, exclusion of errors/in-progress/source metadata, content clipping, completed-message persistence, corrupted/version-mismatched storage recovery, and omission of streaming temporary state.

- [ ] **Step 2: Run utility tests and verify RED**

  ```powershell
  npm test -- src/chat --reporter=verbose
  ```

- [ ] **Step 3: Implement minimal protocol utilities**

  Decode UTF-8 incrementally, normalize CRLF, buffer until blank event separators, parse named events, and drive callbacks without simulating tokens. Use a versioned JSON session schema and runtime guards rather than trusting stored data.

- [ ] **Step 4: Run utility tests and verify GREEN**

  Run the same command and require zero failures.

### Task 5: React conversation controller and independent evidence snapshots

**Files:**
- Create: `frontend/src/chat/reducer.ts`
- Create: `frontend/src/chat/useConversation.ts`
- Test: `frontend/src/chat/reducer.test.ts`
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/App.test.tsx`

**Interfaces:**
- Produces: reducer actions for submit, status, token, sources, done, error, stopped, select answer/source, clear, and hydrate
- Produces: `useConversation()` controller with `send`, `stop`, `clear`, and `newConversation`
- Guarantees: every assistant message owns an immutable sources array

- [ ] **Step 1: Write failing reducer and integration tests**

  Cover consecutive user messages, token routing to the correct assistant ID, independent source snapshots, old-answer selection, isolated errors, abort-to-stopped, restored completed messages, and clear/new conversation.

- [ ] **Step 2: Run focused frontend tests and verify RED**

  ```powershell
  npm test -- src/chat/reducer.test.ts src/App.test.tsx --reporter=verbose
  ```

- [ ] **Step 3: Implement reducer and hook**

  Use `useReducer`, one active `AbortController`, ID-based event routing, and storage writes derived from stable state. Do not introduce a global state library.

- [ ] **Step 4: Run focused tests and verify GREEN**

  Run the same command and require zero failures.

### Task 6: Multi-message workbench UI without redesign

**Files:**
- Modify: `frontend/src/components/ChatPanel.tsx`
- Modify: `frontend/src/components/UserMessage.tsx`
- Modify: `frontend/src/components/AssistantAnswer.tsx`
- Modify: `frontend/src/components/SourceCitation.tsx`
- Modify: `frontend/src/components/Composer.tsx`
- Modify: `frontend/src/components/EvidencePanel.tsx`
- Modify: `frontend/src/components/EvidenceCard.tsx`
- Modify: `frontend/src/components/TopBar.tsx`
- Modify: `frontend/src/index.css`
- Test: `frontend/src/App.test.tsx`

**Interfaces:**
- Consumes: conversation controller and message array
- Produces: scrollable transcript, welcome state, streaming/refusal/error/stopped states, stable composer, clear/new/stop actions, and selected-answer evidence panel

- [ ] **Step 1: Extend failing UI behavior tests**

  Assert visible prior turns, accessible message selection, selected old evidence, preparing/no-source evidence states, duplicate-submit prevention, stop button, clear button, and auto-scroll target.

- [ ] **Step 2: Run UI tests and verify RED**

  ```powershell
  npm test -- src/App.test.tsx --reporter=verbose
  ```

- [ ] **Step 3: Implement focused visual adaptations**

  Retain the warm-gray canvas, white panels, deep-blue primary, teal evidence spine, typography, and three-column dimensions. Replace the single answer with a rhythmically spaced transcript; keep user questions narrow, assistant answers document-like, composer fixed, and evidence tied to the selected assistant message.

- [ ] **Step 4: Run frontend suite and production build**

  ```powershell
  npm test -- --reporter=verbose
  npm run build
  ```

### Task 7: Full verification, fake scenarios, screenshot, and feature commit

**Files:**
- Modify: `README.md`
- Modify: `.env.example`
- Create or modify: focused fake smoke/check scripts only if existing maintenance commands cannot express the scenarios

**Interfaces:**
- Produces: verified bounded conversational behavior without real DeepSeek calls
- Produces: final commit `feat: add bounded conversational RAG context`

- [ ] **Step 1: Run all required Python checks**

  Run compileall, full unit/integration/E2E/API/SSE tests, `pip check`, offline health check, fake smoke test, `release_check.py`, and `git diff --check`.

- [ ] **Step 2: Run all frontend checks**

  Run the full Vitest suite and production build.

- [ ] **Step 3: Exercise four fake acceptance scenarios**

  Verify follow-up rewriting for Chunk Overlap limitations, follow-up explanation for splitter stability, OCR refusal based only on current retrieval, and malicious history remaining inert.

- [ ] **Step 4: Capture and inspect a 1440×900 browser screenshot**

  Use the local Vite server and a controlled fake streaming client, inspect hierarchy/scroll/evidence association, apply one focused correction if needed, then rebuild and recapture.

- [ ] **Step 5: Audit and commit**

  Confirm no secrets, runtime uploads, Chroma data, screenshots, or build output are staged. Commit the complete feature as:

  ```text
  feat: add bounded conversational RAG context
  ```

  Do not push.
