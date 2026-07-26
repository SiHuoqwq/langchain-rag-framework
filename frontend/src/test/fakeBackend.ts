import { vi } from "vitest";

import type {
  ApiDocument,
  HealthResponse,
  PublicConfigResponse,
} from "../api/contracts";

export const initialDocument: ApiDocument = {
  document_key: "uploads/guide.md",
  original_filename: "guide.md",
  file_type: "markdown",
  file_size: 256,
  chunk_count: 4,
  created_at: "2026-07-28T01:00:00Z",
  updated_at: "2026-07-28T02:00:00Z",
  status: "ready",
};

export class FakeWorkbenchBackend {
  documents: ApiDocument[];
  healthNetworkError = false;
  documentNetworkError = false;
  uploadError: { code: string; message: string; status: number } | null =
    null;
  deleteError: { code: string; message: string; status: number } | null =
    null;
  chatRequests: Array<Record<string, unknown>> = [];
  uploadRequests = 0;

  readonly fetch = vi.fn(
    async (
      input: RequestInfo | URL,
      init?: RequestInit,
    ): Promise<Response> => {
      const url = new URL(String(input), "http://frontend.test");
      const path = url.pathname;

      if (path === "/api/health") {
        if (this.healthNetworkError) {
          throw new TypeError("backend unavailable");
        }
        return jsonResponse(this.health());
      }
      if (path === "/api/config") {
        return jsonResponse(this.config());
      }
      if (path === "/api/documents" && (!init?.method || init.method === "GET")) {
        if (this.documentNetworkError) {
          throw new TypeError("documents unavailable");
        }
        return jsonResponse({
          documents: this.documents,
          count: this.documents.length,
        });
      }
      if (path === "/api/documents/upload") {
        this.uploadRequests += 1;
        if (this.uploadError) {
          return apiError(this.uploadError);
        }
        const file = (init?.body as FormData).get("file") as File;
        const created: ApiDocument = {
          ...initialDocument,
          document_key: `uploads/${file.name}`,
          original_filename: file.name,
          file_size: file.size,
        };
        this.documents = [
          ...this.documents.filter(
            (item) => item.document_key !== created.document_key,
          ),
          created,
        ];
        return jsonResponse(
          { success: true, document: created },
          201,
        );
      }
      if (
        path.startsWith("/api/documents/") &&
        init?.method === "DELETE"
      ) {
        if (this.deleteError) {
          return apiError(this.deleteError);
        }
        const encodedKey = path.slice("/api/documents/".length);
        const documentKey = decodeURIComponent(encodedKey);
        const existing = this.documents.find(
          (item) => item.document_key === documentKey,
        );
        this.documents = this.documents.filter(
          (item) => item.document_key !== documentKey,
        );
        return jsonResponse({
          success: true,
          document_key: documentKey,
          deleted_chunk_count: existing?.chunk_count ?? 0,
          deleted_file_count: existing ? 1 : 0,
        });
      }
      if (path === "/api/chat/stream") {
        const request = JSON.parse(String(init?.body));
        this.chatRequests.push(request);
        return streamResponse(
          `第${this.chatRequests.length}轮真实流式回答`,
          this.documents[0] ?? initialDocument,
        );
      }
      return apiError({
        code: "NOT_FOUND",
        message: "测试接口不存在。",
        status: 404,
      });
    },
  );

  constructor(documents: ApiDocument[] = [initialDocument]) {
    this.documents = [...documents];
  }

  private health(): HealthResponse {
    return {
      status: "ok",
      embedding: {
        status: "ready",
        model: "BAAI/bge-small-zh-v1.5",
        dimension: 512,
      },
      vector_store: {
        status: "ready",
        collection: "rag_documents",
        document_count: this.documents.length,
        chunk_count: this.documents.reduce(
          (total, document) => total + document.chunk_count,
          0,
        ),
      },
      llm: {
        status: "configured",
        model: "deepseek-test",
      },
    };
  }

  private config(): PublicConfigResponse {
    return {
      retrieval_mode: "similarity",
      top_k: 4,
      chunk_size: 450,
      chunk_overlap: 80,
      context_budget: 6000,
      max_cosine_distance: 0.45,
      supported_file_types: ["pdf", "txt", "markdown"],
      max_upload_size: 20 * 1024 * 1024,
    };
  }
}

function streamResponse(
  answer: string,
  document: ApiDocument,
): Response {
  const encoder = new TextEncoder();
  const events = [
    ["status", { stage: "retrieving" }],
    ["token", { content: answer }],
    [
      "sources",
      {
        sources: [
          {
            source_id: "S1",
            document_key: document.document_key,
            filename: document.original_filename,
            page: null,
            chunk_index: 0,
            start_index: 0,
            content: "这是来自当前知识库的脱敏证据片段。",
            used_in_prompt: true,
            distance: 0.12,
          },
        ],
      },
    ],
    ["done", { refused: false, elapsed_ms: 24 }],
  ]
    .map(
      ([event, data]) =>
        `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`,
    )
    .join("");
  return new Response(
    new ReadableStream({
      start(controller) {
        controller.enqueue(encoder.encode(events));
        controller.close();
      },
    }),
    {
      status: 200,
      headers: {
        "Content-Type": "text/event-stream; charset=utf-8",
      },
    },
  );
}

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function apiError(error: {
  code: string;
  message: string;
  status: number;
}): Response {
  return jsonResponse(
    {
      error: {
        code: error.code,
        message: error.message,
        details: null,
      },
    },
    error.status,
  );
}
