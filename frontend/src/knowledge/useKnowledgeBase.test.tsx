import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { ApiClientError } from "../api/client";
import type {
  ApiDocument,
  HealthResponse,
  PublicConfigResponse,
} from "../api/contracts";
import type { WorkbenchApi } from "../api/workbench";
import { useKnowledgeBase } from "./useKnowledgeBase";

const documentRecord: ApiDocument = {
  document_key: "uploads/guide.md",
  original_filename: "guide.md",
  file_type: "markdown",
  file_size: 256,
  chunk_count: 4,
  created_at: "2026-07-28T01:00:00Z",
  updated_at: "2026-07-28T02:00:00Z",
  status: "ready",
};

const config: PublicConfigResponse = {
  retrieval_mode: "similarity",
  top_k: 4,
  chunk_size: 450,
  chunk_overlap: 80,
  context_budget: 6000,
  max_cosine_distance: 0.45,
  supported_file_types: ["pdf", "txt", "markdown"],
  max_upload_size: 1024,
};

describe("useKnowledgeBase", () => {
  it("loads health, config, and the real document list on mount", async () => {
    const api = createStatefulApi([documentRecord]);
    const { result } = renderHook(() => useKnowledgeBase(api));

    expect(result.current.health.status).toBe("loading");
    expect(result.current.documents.status).toBe("loading");

    await waitFor(() => {
      expect(result.current.health.status).toBe("ready");
      expect(result.current.documents.status).toBe("ready");
    });

    expect(result.current.documents.items).toEqual([documentRecord]);
    expect(result.current.config.data?.max_upload_size).toBe(1024);
  });

  it("contains health and document network failures without crashing", async () => {
    const failure = new ApiClientError({
      code: "NETWORK_ERROR",
      message: "无法连接后端服务，请检查服务是否已启动。",
    });
    const api = createStatefulApi([], {
      healthError: failure,
      documentError: failure,
    });
    const { result } = renderHook(() => useKnowledgeBase(api));

    await waitFor(() => {
      expect(result.current.health.status).toBe("error");
      expect(result.current.documents.status).toBe("error");
    });

    expect(result.current.health.error).toBe(
      "无法连接后端服务，请检查服务是否已启动。",
    );
    expect(result.current.documents.items).toEqual([]);
  });

  it("refreshes documents and health statistics after upload", async () => {
    const api = createStatefulApi([]);
    const { result } = renderHook(() => useKnowledgeBase(api));
    await waitFor(() =>
      expect(result.current.documents.status).toBe("ready"),
    );

    await act(async () => {
      await result.current.upload(
        new File(["# 新文档"], "guide.md", {
          type: "text/markdown",
        }),
      );
    });

    expect(result.current.uploadState.phase).toBe("success");
    expect(result.current.documents.items).toEqual([documentRecord]);
    expect(
      result.current.health.data?.vector_store.document_count,
    ).toBe(1);
  });

  it("shows a safe upload failure and keeps the existing document list", async () => {
    const api = createStatefulApi([documentRecord], {
      uploadError: new ApiClientError({
        code: "DOCUMENT_INGESTION_FAILED",
        message: "文档处理失败，请检查文件内容后重试。",
        status: 422,
      }),
    });
    const { result } = renderHook(() => useKnowledgeBase(api));
    await waitFor(() =>
      expect(result.current.documents.status).toBe("ready"),
    );

    await act(async () => {
      await result.current.upload(
        new File(["body"], "new.md"),
      );
    });

    expect(result.current.uploadState).toMatchObject({
      phase: "error",
      message: "文档处理失败，请检查文件内容后重试。",
    });
    expect(result.current.documents.items).toEqual([documentRecord]);
  });

  it("removes a document and refreshes the health count", async () => {
    const api = createStatefulApi([documentRecord]);
    const { result } = renderHook(() => useKnowledgeBase(api));
    await waitFor(() =>
      expect(result.current.documents.status).toBe("ready"),
    );

    await act(async () => {
      await result.current.remove(documentRecord.document_key);
    });

    expect(result.current.deleteState.phase).toBe("success");
    expect(result.current.documents.items).toEqual([]);
    expect(
      result.current.health.data?.vector_store.document_count,
    ).toBe(0);
  });

  it("recovers from delete failure without removing the document", async () => {
    const api = createStatefulApi([documentRecord], {
      deleteError: new ApiClientError({
        code: "VECTOR_STORE_UNAVAILABLE",
        message: "向量知识库暂时不可用。",
        status: 503,
      }),
    });
    const { result } = renderHook(() => useKnowledgeBase(api));
    await waitFor(() =>
      expect(result.current.documents.status).toBe("ready"),
    );

    await act(async () => {
      await result.current.remove(documentRecord.document_key);
    });

    expect(result.current.deleteState).toMatchObject({
      phase: "error",
      message: "向量知识库暂时不可用。",
    });
    expect(result.current.documents.items).toEqual([documentRecord]);
  });

  it("ignores an older document response that finishes after upload refresh", async () => {
    let resolveInitial:
      | ((value: { documents: ApiDocument[]; count: number }) => void)
      | undefined;
    let documentCalls = 0;
    const base = createStatefulApi([]);
    const api: WorkbenchApi = {
      ...base,
      getDocuments: async () => {
        documentCalls += 1;
        if (documentCalls === 1) {
          return new Promise((resolve) => {
            resolveInitial = resolve;
          });
        }
        return {
          documents: [documentRecord],
          count: 1,
        };
      },
    };
    const { result } = renderHook(() => useKnowledgeBase(api));

    await act(async () => {
      await result.current.upload(new File(["body"], "guide.md"));
    });
    expect(result.current.documents.items).toEqual([documentRecord]);

    await act(async () => {
      resolveInitial?.({ documents: [], count: 0 });
    });
    expect(result.current.documents.items).toEqual([documentRecord]);
  });

  it("keeps the uploaded document but reports a post-upload refresh failure", async () => {
    let documentCalls = 0;
    const base = createStatefulApi([]);
    const api: WorkbenchApi = {
      ...base,
      getDocuments: async () => {
        documentCalls += 1;
        if (documentCalls === 1) {
          return { documents: [], count: 0 };
        }
        throw new ApiClientError({
          code: "NETWORK_ERROR",
          message: "文档列表刷新失败。",
        });
      },
    };
    const { result } = renderHook(() => useKnowledgeBase(api));
    await waitFor(() =>
      expect(result.current.documents.status).toBe("ready"),
    );

    await act(async () => {
      await result.current.upload(new File(["body"], "guide.md"));
    });

    expect(result.current.uploadState).toMatchObject({
      phase: "error",
      message: "文档已上传，但状态刷新失败，请重新加载。",
    });
    expect(result.current.documents.items).toEqual([documentRecord]);
  });

  it("removes the document locally but reports a post-delete refresh failure", async () => {
    let documentCalls = 0;
    const base = createStatefulApi([documentRecord]);
    const api: WorkbenchApi = {
      ...base,
      getDocuments: async () => {
        documentCalls += 1;
        if (documentCalls === 1) {
          return { documents: [documentRecord], count: 1 };
        }
        throw new ApiClientError({
          code: "NETWORK_ERROR",
          message: "文档列表刷新失败。",
        });
      },
    };
    const { result } = renderHook(() => useKnowledgeBase(api));
    await waitFor(() =>
      expect(result.current.documents.status).toBe("ready"),
    );

    await act(async () => {
      await result.current.remove(documentRecord.document_key);
    });

    expect(result.current.deleteState).toMatchObject({
      phase: "error",
      message: "文档已删除，但状态刷新失败，请重新加载。",
    });
    expect(result.current.documents.items).toEqual([]);
  });
});

function createStatefulApi(
  initialDocuments: ApiDocument[],
  failures: {
    healthError?: Error;
    documentError?: Error;
    uploadError?: Error;
    deleteError?: Error;
  } = {},
): WorkbenchApi {
  let documents = [...initialDocuments];

  const health = (): HealthResponse => ({
    status: "ok",
    embedding: {
      status: "ready",
      model: "BAAI/bge-small-zh-v1.5",
      dimension: 512,
    },
    vector_store: {
      status: "ready",
      collection: "rag_documents",
      document_count: documents.length,
      chunk_count: documents.reduce(
        (total, item) => total + item.chunk_count,
        0,
      ),
    },
    llm: {
      status: "configured",
      model: "deepseek-test",
    },
  });

  return {
    async getHealth() {
      if (failures.healthError) throw failures.healthError;
      return health();
    },
    async getDocuments() {
      if (failures.documentError) throw failures.documentError;
      return { documents: [...documents], count: documents.length };
    },
    async getConfig() {
      return config;
    },
    async uploadDocument() {
      if (failures.uploadError) throw failures.uploadError;
      documents = [documentRecord];
      return { success: true, document: documentRecord };
    },
    async deleteDocument(documentKey) {
      if (failures.deleteError) throw failures.deleteError;
      documents = documents.filter(
        (item) => item.document_key !== documentKey,
      );
      return {
        success: true,
        document_key: documentKey,
        deleted_chunk_count: 4,
        deleted_file_count: 1,
      };
    },
  };
}
