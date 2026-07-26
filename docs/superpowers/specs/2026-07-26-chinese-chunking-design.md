# Chinese-Aware Chunking Design

## Scope

Improve only document splitting, its tests, offline diagnostics, safe local reindexing, and related documentation. Keep the existing `RecursiveCharacterTextSplitter`, the 450-character chunk size, the 80-character overlap, environment overrides, preprocessing, Embedding validation, Chroma integration, and Streamlit runtime.

FastAPI, React, BM25, Hybrid Search, Reranking, OCR, LangGraph, and custom Token sliding windows are out of scope.

## Splitter behavior

Configure these ordered regex separator levels explicitly:

```python
(
    "\n\n",
    "\n",
    r"[。！？；]",
    r"[.!?]\s+",
    " ",
    "",
)
```

Use `keep_separator="end"` and `is_separator_regex=True`. Grouping equivalent Chinese and English sentence terminators prevents the first punctuation type found from monopolizing a recursive level. Sentence punctuation remains attached to the sentence it terminates, Markdown paragraphs and headings retain higher priority, and the empty separator remains the final character-level fallback.

Overlap remains best-effort. Acceptance is based on natural boundaries, nonzero overlap in suitable multi-sentence paragraphs, bounded duplication, and BGE Token safety—not exact 80-character duplication at every boundary.

## Tests

Add realistic tests for:

- Chinese multi-sentence paragraphs with `。！？；`.
- A Chinese overlong sentence requiring character fallback.
- Markdown headings, paragraphs, lists, Chinese punctuation, and English sentences.
- PDF, TXT, and Markdown routing through `IngestionService` and the unified splitter.
- Environment overrides and invalid size relationships.
- Offline diagnostic calculations and privacy-safe output.
- Reindex planning and safe staging behavior.

Tests must be written and observed failing before production changes.

## Offline diagnostics

Add a read-only CLI for a specified supported file. It reports Chunk character and Token counts, min/max/mean/P50/P90, start positions, adjacent exact character and Token overlap, boundary type, oversized status, adjacent duplicate ratio, and masked boundary samples. It never prints document bodies, absolute source paths, API keys, or LLM configuration.

An optional legacy comparison runs the same cleaned input through the former default separator behavior.

## Safe reindex

Add an explicit maintenance CLI:

- Default behavior is dry-run.
- Mutation requires `--apply`.
- Discover source files from the current collection without printing full paths.
- Build a complete replacement collection in a separate temporary persistence directory using the existing `IngestionService`.
- Validate document count, Chunk count, collection metadata, Embedding model, and vector dimension before switching.
- Close all Chroma clients before filesystem operations.
- Move the old Chroma directory to a timestamped ignored backup.
- Move the verified staging directory into the configured production location.
- If switching fails, restore the backup.
- Never rebuild automatically during application startup.

## Documentation

Document the explicit separators, best-effort overlap semantics, diagnostic command, reindex command, backup behavior, and the need to rebuild indexes after splitter-policy changes.
