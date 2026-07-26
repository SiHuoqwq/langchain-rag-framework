import { describe, expect, it, vi } from "vitest";

import { ApiClientError } from "./client";
import { createWorkbenchApi } from "./workbench";
import { validateUploadFile } from "./validation";

const healthPayload = {
  status: "ok",
  embedding: {
    status: "ready",
    model: "BAAI/bge-small-zh-v1.5",
    dimension: 512,
  },
  vector_store: {
    status: "ready",
    collection: "rag_documents",
    document_count: 1,
    chunk_count: 4,
  },
  llm: {
    status: "configured",
    model: "deepseek-test",
  },
};

const documentPayload = {
  document_key: "uploads/guide.md",
  original_filename: "guide.md",
  file_type: "markdown",
  file_size: 128,
  chunk_count: 4,
  created_at: "2026-07-28T01:00:00Z",
  updated_at: "2026-07-28T02:00:00Z",
  status: "ready",
};

describe("workbench API", () => {
  it("accepts a structured degraded health payload returned with HTTP 503", async () => {
    const fetcher = vi.fn(async () =>
      jsonResponse(
        {
          ...healthPayload,
          status: "degraded",
          vector_store: { status: "unavailable" },
        },
        503,
      ),
    );
    const api = createWorkbenchApi({ fetcher });

    const health = await api.getHealth();

    expect(health.status).toBe("degraded");
    expect(health.vector_store.status).toBe("unavailable");
  });

  it("loads document and public config contracts", async () => {
    const fetcher = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/documents")) {
        return jsonResponse({ documents: [documentPayload], count: 1 });
      }
      return jsonResponse({
        retrieval_mode: "similarity",
        top_k: 4,
        chunk_size: 450,
        chunk_overlap: 80,
        context_budget: 6000,
        max_cosine_distance: 0.45,
        supported_file_types: ["pdf", "txt", "markdown"],
        max_upload_size: 20 * 1024 * 1024,
      });
    });
    const api = createWorkbenchApi({ fetcher });

    const [documents, config] = await Promise.all([
      api.getDocuments(),
      api.getConfig(),
    ]);

    expect(documents.documents[0]).toEqual(documentPayload);
    expect(config.max_upload_size).toBe(20 * 1024 * 1024);
  });

  it("uploads multipart data without manually setting a content type", async () => {
    let receivedInit: RequestInit | undefined;
    const fetcher = vi.fn(async (
      _input: RequestInfo | URL,
      init?: RequestInit,
    ) => {
      receivedInit = init;
      return jsonResponse({
        success: true,
        document: documentPayload,
      }, 201);
    });
    const api = createWorkbenchApi({ fetcher });
    const file = new File(["# 有效文档"], "guide.md", {
      type: "text/markdown",
    });

    const result = await api.uploadDocument(file);

    expect(result.document.document_key).toBe("uploads/guide.md");
    expect(receivedInit?.method).toBe("POST");
    expect(receivedInit?.body).toBeInstanceOf(FormData);
    expect(receivedInit?.headers).toBeUndefined();
  });

  it("encodes a document key as one safe URL path value before deletion", async () => {
    let receivedUrl = "";
    const fetcher = vi.fn(async (
      input: RequestInfo | URL,
      _init?: RequestInit,
    ) => {
      receivedUrl = String(input);
      return jsonResponse({
        success: true,
        document_key: "uploads/folder/guide.md",
        deleted_chunk_count: 4,
        deleted_file_count: 1,
      });
    });
    const api = createWorkbenchApi({ fetcher });

    await api.deleteDocument("uploads/folder/guide.md");

    expect(receivedUrl).toBe(
      "/api/documents/uploads%2Ffolder%2Fguide.md",
    );
  });

  it("rejects valid JSON that does not match any public API contract", async () => {
    const api = createWorkbenchApi({
      fetcher: vi.fn(async () => jsonResponse({})),
    });
    const file = new File(["body"], "guide.md");

    for (const request of [
      api.getHealth(),
      api.getDocuments(),
      api.getConfig(),
      api.uploadDocument(file),
      api.deleteDocument("uploads/guide.md"),
    ]) {
      await expect(request).rejects.toMatchObject({
        code: "INVALID_RESPONSE",
        message: "后端返回了无法识别的数据结构。",
      });
    }
  });
});

describe("upload validation", () => {
  const limits = {
    supportedFileTypes: ["pdf", "txt", "markdown"],
    maxUploadSize: 1024,
  };

  it("accepts PDF, TXT, MD, and Markdown extension aliases", () => {
    for (const name of ["a.pdf", "a.txt", "a.md", "a.markdown"]) {
      expect(() =>
        validateUploadFile(
          new File(["valid"], name),
          limits,
        ),
      ).not.toThrow();
    }
  });

  it("rejects unsupported, empty, and oversized files before upload", () => {
    expect(() =>
      validateUploadFile(new File(["x"], "script.exe"), limits),
    ).toThrowError(
      expect.objectContaining({ code: "UNSUPPORTED_FILE_TYPE" }),
    );
    expect(() =>
      validateUploadFile(new File([], "empty.md"), limits),
    ).toThrowError(
      expect.objectContaining({ code: "EMPTY_FILE" }),
    );
    expect(() =>
      validateUploadFile(
        new File([new Uint8Array(1025)], "large.pdf"),
        limits,
      ),
    ).toThrowError(
      expect.objectContaining({ code: "FILE_TOO_LARGE" }),
    );
  });

  it("uses safe upload errors suitable for direct display", () => {
    try {
      validateUploadFile(new File([], "empty.md"), limits);
      throw new Error("validation should fail");
    } catch (error) {
      expect(error).toBeInstanceOf(ApiClientError);
      expect((error as Error).message).not.toContain("D:/");
    }
  });
});

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}
