import { describe, expect, it, vi } from "vitest";

import {
  ApiClientError,
  apiUrl,
  requestJson,
} from "./client";

describe("shared API client", () => {
  it("joins a configured base URL without hardcoding a production host", () => {
    expect(apiUrl("/api/health", "http://127.0.0.1:8000/")).toBe(
      "http://127.0.0.1:8000/api/health",
    );
    expect(apiUrl("/api/health", "")).toBe("/api/health");
  });

  it("maps the FastAPI error envelope into a safe typed error", async () => {
    const fetcher = vi.fn(async () =>
      new Response(
        JSON.stringify({
          error: {
            code: "DOCUMENT_NOT_FOUND",
            message: "未找到指定文档。",
            details: null,
          },
        }),
        {
          status: 404,
          headers: { "Content-Type": "application/json" },
        },
      ),
    );

    await expect(
      requestJson("/api/documents/missing", { fetcher }),
    ).rejects.toMatchObject({
      name: "ApiClientError",
      code: "DOCUMENT_NOT_FOUND",
      message: "未找到指定文档。",
      status: 404,
    });
  });

  it("converts network and malformed JSON failures without leaking internals", async () => {
    const networkFetcher = vi.fn(async () => {
      throw new TypeError("socket path D:/private and provider details");
    });
    const malformedFetcher = vi.fn(async () =>
      new Response("<html>proxy failure</html>", {
        status: 200,
        headers: { "Content-Type": "text/html" },
      }),
    );

    await expect(
      requestJson("/api/health", { fetcher: networkFetcher }),
    ).rejects.toMatchObject({
      code: "NETWORK_ERROR",
      message: "无法连接后端服务，请检查服务是否已启动。",
    });
    await expect(
      requestJson("/api/health", { fetcher: malformedFetcher }),
    ).rejects.toMatchObject({
      code: "INVALID_RESPONSE",
      message: "后端返回了无法解析的数据。",
    });
  });

  it("preserves AbortError so callers can distinguish user cancellation", async () => {
    const fetcher = vi.fn(async () => {
      throw new DOMException("aborted", "AbortError");
    });

    await expect(
      requestJson("/api/health", { fetcher }),
    ).rejects.toMatchObject({ name: "AbortError" });
  });

  it("exports an error type suitable for UI-safe fallbacks", () => {
    const error = new ApiClientError({
      code: "TEST_ERROR",
      message: "可公开错误",
      status: 503,
    });

    expect(error).toBeInstanceOf(Error);
    expect(error.details).toBeNull();
  });
});
