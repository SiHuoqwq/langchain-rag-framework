# Fullstack Document Workflow Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace production document mocks with the real FastAPI health, config, document lifecycle, and existing POST-SSE chat workflow while preserving bounded conversation behavior.

**Architecture:** A small `frontend/src/api` boundary owns base-URL resolution, safe JSON/error parsing, and all non-chat endpoints. A `useKnowledgeBase` application hook coordinates health, config, documents, upload, delete, and refresh state. Existing conversation/SSE modules remain intact except for consuming shared URL/error helpers and runtime retrieval options.

**Tech Stack:** React 19, TypeScript, Vite, native Fetch/ReadableStream, FastAPI, Vitest, Testing Library, Playwright Core.

## Global Constraints

- Work only on `feature/fullstack-rag-workbench`; never rewrite existing commits.
- Production always uses the real API and never silently falls back to mock documents.
- Do not add Hybrid Search, Reranker, OCR, persistent conversations, new pages, or real DeepSeek calls in automation.
- Keep SSE parsing, bounded history, source snapshots, AbortController, and sessionStorage behavior.
- API base URL comes from `VITE_API_BASE_URL`; an empty value uses the Vite same-origin proxy.
- Upload supports PDF, TXT, MD, and Markdown; client validation does not replace server validation.
- Use normal fast-forward Git operations only; never force push.

---

### Task 1: Shared API Boundary

**Files:**
- Create: `frontend/src/api/client.ts`
- Create: `frontend/src/api/contracts.ts`
- Create: `frontend/src/api/workbench.ts`
- Create: `frontend/src/api/validation.ts`
- Create: `frontend/src/api/client.test.ts`
- Create: `frontend/src/api/workbench.test.ts`
- Modify: `frontend/src/chat/client.ts`

**Interfaces:**
- Produces: `apiUrl(path)`, `requestJson<T>()`, `ApiClientError`, `workbenchApi`, `validateUploadFile()`.
- Consumes: FastAPI public health, documents, upload, delete, config, and error payloads.

- [ ] Write failing tests for base URL handling, structured FastAPI errors, network errors, malformed JSON, document-key encoding, multipart upload, and file validation.
- [ ] Run `npm test -- --run src/api` and confirm failures are caused by missing API modules.
- [ ] Implement the smallest shared client and endpoint wrappers that satisfy the contracts.
- [ ] Refactor existing chat streaming to use shared URL and safe HTTP error parsing without changing the SSE parser.
- [ ] Re-run API and existing SSE tests.

### Task 2: Knowledge Base Application State

**Files:**
- Create: `frontend/src/knowledge/useKnowledgeBase.ts`
- Create: `frontend/src/knowledge/useKnowledgeBase.test.tsx`
- Modify: `frontend/src/types.ts`

**Interfaces:**
- Produces: health/config/document load states, `refreshHealth`, `refreshDocuments`, `upload`, and `remove`.
- Consumes: `workbenchApi` and pure upload validation.

- [ ] Write failing hook tests for initial success/failure, empty documents, upload refresh, delete refresh, and operation failure recovery.
- [ ] Run the focused test and verify missing behavior.
- [ ] Implement state transitions with safe messages and no mock fallback.
- [ ] Re-run hook tests and refactor only after green.

### Task 3: Real Health and Document UI

**Files:**
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/components/AppShell.tsx`
- Modify: `frontend/src/components/TopBar.tsx`
- Modify: `frontend/src/components/StatusBadge.tsx`
- Modify: `frontend/src/components/KnowledgePanel.tsx`
- Modify: `frontend/src/components/DocumentList.tsx`
- Modify: `frontend/src/components/DocumentListItem.tsx`
- Create: `frontend/src/components/DeleteDocumentDialog.tsx`
- Modify: `frontend/src/index.css`
- Modify: `frontend/src/App.test.tsx`

**Interfaces:**
- Production `App` consumes `useKnowledgeBase()` with the real default API.
- Knowledge panel emits selected files and confirmed document keys; it never constructs HTTP requests.

- [ ] Replace production mock assertions with failing real-API UI tests for health success/failure, document loading/success/empty/failure, upload success/failure/type validation, delete success/failure, and refresh.
- [ ] Run `npm test -- --run src/App.test.tsx` and verify failures.
- [ ] Wire `App` and panels to application state; add drag/drop, file picker, indeterminate progress, feedback, retry, and confirmation UI.
- [ ] Preserve the existing visual tokens and three-column layout.
- [ ] Re-run focused UI tests.

### Task 4: Empty Knowledge Base and Evidence Integrity

**Files:**
- Modify: `frontend/src/components/ChatPanel.tsx`
- Modify: `frontend/src/components/Composer.tsx`
- Modify: `frontend/src/components/EvidencePanel.tsx`
- Modify: `frontend/src/components/EvidenceCard.tsx`
- Modify: `frontend/src/chat/useConversation.ts`
- Modify: `frontend/src/App.test.tsx`

**Interfaces:**
- `ChatPanel` consumes `canAsk`, a disabled reason, and current knowledge readiness.
- `EvidencePanel` consumes known document keys only to label deleted sources; snapshots remain immutable.

- [ ] Add failing tests proving an empty library cannot send, upload restores the composer, deletion preserves chat, and old sources are marked deleted.
- [ ] Implement minimal prop/state changes without changing parser, reducer, history builder, or storage schema.
- [ ] Feed runtime retrieval settings into existing `useConversation` requests while preserving default server behavior.
- [ ] Re-run App, chat, storage, reducer, and SSE tests.

### Task 5: Browser Full-Workflow Fixture and Documentation

**Files:**
- Create: `tests/e2e/fake_fullstack_api.py`
- Create: `frontend/scripts/fullstack-browser-smoke.mjs`
- Modify: `frontend/package.json`
- Modify: `frontend/.env.example`
- Modify: `README.md`
- Modify: `CHANGELOG.md`

**Interfaces:**
- Fake server builds the real FastAPI routers with injected local fakes and never reads a DeepSeek key.
- Browser smoke drives real HTTP through Vite and FastAPI: empty → upload → two SSE turns → source switching → reload → delete → empty.

- [ ] Add a fake fullstack API fixture that exercises real routers and a deterministic fake query service.
- [ ] Add a Playwright smoke script with literal assertions for both history payloads and every lifecycle step.
- [ ] Document production startup, optional API base URL, and real DeepSeek manual acceptance steps.
- [ ] Run both servers and execute the browser smoke at 1440×900.
- [ ] Save final screenshot under `D:\Codex\Outputs\rag-workbench-fullstack\`.

### Task 6: Release Gate, Review, Commit, and Push

**Files:**
- Verify all changed files.

**Interfaces:**
- Produces one commit: `feat: complete fullstack document workflow`.

- [ ] Run Python compileall, unit, integration, E2E, FastAPI, frontend, SSE, build, pip check, offline health, fake smoke, release check, and `git diff --check`.
- [ ] Review the complete diff and scan tracked/staged files for secrets and runtime data.
- [ ] Commit without rewriting history.
- [ ] Re-run the sensitive-file scan.
- [ ] Push normally to `origin/feature/fullstack-rag-workbench` without force, PR, merge, tag, or release.
- [ ] Verify local/remote HEAD equality, clean worktree, and unchanged `main`.
