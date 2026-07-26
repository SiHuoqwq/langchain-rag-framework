# Chinese-Aware Chunking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Chinese and English sentence boundaries explicit in the existing recursive splitter, add privacy-safe diagnostics, and safely rebuild the current local index.

**Architecture:** Keep `RecursiveCharacterTextSplitter` and centralized settings. Add explicit separators with end-preservation, focused diagnostic helpers plus a thin CLI, and a dry-run-first staging-and-backup reindex CLI that reuses `IngestionService`.

**Tech Stack:** Python 3.10.11, LangChain Text Splitters 0.3.5, BGE Sentence Transformers, ChromaDB 0.5.23, unittest.

## Global Constraints

- Keep `chunk_size=450` characters and `chunk_overlap=80` characters by default.
- Preserve `TEXT_SPLITTER_CHUNK_SIZE` and `TEXT_SPLITTER_CHUNK_OVERLAP`.
- Keep `RecursiveCharacterTextSplitter`; do not add a custom Token sliding window.
- Do not expose document bodies, secrets, or absolute paths in diagnostic output.
- Reindex only through an explicit maintenance command and retain a recoverable backup.
- Do not add FastAPI, React, BM25, Hybrid Search, Reranking, OCR, or LangGraph.

---

### Task 1: Chinese-aware splitter

**Files:**
- Modify: `tests/unit/test_text_splitters.py`
- Modify: `src/rag/text_splitters/factory.py`

**Interfaces:**
- Produces: `DEFAULT_SEPARATORS: tuple[str, ...]`
- Produces: `create_text_splitter(...) -> RecursiveCharacterTextSplitter`

- [ ] Add failing tests for explicit separators, end-preserved punctuation, Chinese multi-sentence overlap, long-sentence fallback, Markdown structure, and existing validation.
- [ ] Run `python -m unittest tests.unit.test_text_splitters` and confirm failures are caused by missing Chinese-aware configuration.
- [ ] Add the explicit separator tuple and pass `separators=list(DEFAULT_SEPARATORS)`, `keep_separator="end"`, and `is_separator_regex=False`.
- [ ] Re-run the focused unit tests and confirm they pass.

### Task 2: Unified Loader path

**Files:**
- Modify: `tests/integration/test_ingestion_flow.py`

**Interfaces:**
- Consumes: `IngestionService.ingest_file(...)`
- Verifies: PDF, TXT, Markdown all receive Chunk metadata from the unified splitter.

- [ ] Add a failing integration assertion that all supported Loader outputs reach the same splitter behavior and preserve natural punctuation.
- [ ] Run the integration test and confirm the old separator behavior fails the new assertion.
- [ ] Make only the minimal splitter adjustment needed by Task 1.
- [ ] Re-run the integration test.

### Task 3: Offline diagnostics

**Files:**
- Create: `src/rag/text_splitters/diagnostics.py`
- Create: `scripts/diagnose_chunking.py`
- Create: `tests/unit/test_chunk_diagnostics.py`

**Interfaces:**
- Produces: structured Chunk and adjacent-boundary diagnostics.
- CLI: `python scripts/diagnose_chunking.py <file> [--compare-legacy]`.

- [ ] Add failing tests for Token statistics, exact overlap, boundary classification, duplicate ratio, oversized reporting, and masked output.
- [ ] Run the diagnostic unit tests and confirm failure because the module does not exist.
- [ ] Implement pure diagnostic helpers and the read-only CLI.
- [ ] Run focused diagnostic tests and a real-file offline command.

### Task 4: Safe local reindex

**Files:**
- Create: `scripts/reindex_knowledge_base.py`
- Create: `tests/unit/test_reindex_knowledge_base.py`
- Modify: `.gitignore`

**Interfaces:**
- CLI: `python scripts/reindex_knowledge_base.py` for dry-run.
- CLI: `python scripts/reindex_knowledge_base.py --apply` for staging, validation, backup, and switch.

- [ ] Add failing tests for dry-run default, staging validation, ignored runtime paths, and rollback-aware directory switching.
- [ ] Run focused tests and confirm failure because the maintenance module does not exist.
- [ ] Implement staging through `IngestionService`, verification, backup retention, and rollback-aware switching.
- [ ] Run focused tests, dry-run, then explicit apply against the current local index.
- [ ] Reopen the rebuilt collection and verify document count, Chunk count, model metadata, and dimension.

### Task 5: Documentation and full verification

**Files:**
- Modify: `README.md`
- Modify: `docs/rag_pipeline.md`
- Modify: `docs/troubleshooting.md`
- Modify: `docs/security.md`

**Interfaces:**
- Documents splitter semantics, diagnostics, reindexing, and remaining zero-overlap cases.

- [ ] Document the separator order, `keep_separator="end"`, best-effort overlap, diagnostic command, and backup-based rebuild.
- [ ] Run unit, integration, E2E, `release_check.py`, `pip check`, offline health check, and the current-document diagnostic.
- [ ] Compare legacy and current Chunk counts, Token distributions, overlap distributions, boundary types, duplication, and masked boundaries.
- [ ] Inspect `git diff`, confirm runtime data remains ignored, and report remaining limitations.
