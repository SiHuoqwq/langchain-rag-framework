import { describe, expect, it, vi } from "vitest";

import { streamChat } from "./client";

function streamResponse(chunks: string[]): Response {
  const encoder = new TextEncoder();
  return new Response(
    new ReadableStream({
      start(controller) {
        chunks.forEach((chunk) => controller.enqueue(encoder.encode(chunk)));
        controller.close();
      },
    }),
    {
      status: 200,
      headers: { "Content-Type": "text/event-stream; charset=utf-8" },
    },
  );
}

describe("streamChat", () => {
  it("uses POST SSE and maps tokens, source snapshots, and completion", async () => {
    const fetcher = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) =>
        streamResponse([
          'event: token\ndata: {"content":"根据"}\n\n',
          'event: sources\ndata: {"sources":[{"source_id":"S1","document_key":"uploads/guide.md","filename":"guide.md","page":2,"chunk_index":3,"start_index":42,"content":"证据摘录","used_in_prompt":true,"distance":0.12}]}\n\n' +
            'event: done\ndata: {"refused":false,"elapsed_ms":45}\n\n',
        ]),
    );
    const tokens: string[] = [];
    const sourceIds: string[] = [];
    let completed = false;

    await streamChat(
      {
        question: "那它有什么限制？",
        history: [
          { role: "user", content: "什么是 Chunk Overlap？" },
          { role: "assistant", content: "它是相邻块的重复内容。" },
        ],
      },
      {
        onToken: (content) => tokens.push(content),
        onSources: (sources) => sourceIds.push(...sources.map(({ id }) => id)),
        onDone: () => {
          completed = true;
        },
      },
      { fetcher },
    );

    expect(tokens).toEqual(["根据"]);
    expect(sourceIds).toEqual(["S1"]);
    expect(completed).toBe(true);
    expect(fetcher).toHaveBeenCalledWith(
      "/api/chat/stream",
      expect.objectContaining({
        method: "POST",
        headers: { "Content-Type": "application/json" },
      }),
    );
    const requestBody = JSON.parse(
      String(fetcher.mock.calls[0][1]?.body),
    );
    expect(requestBody.history).toHaveLength(2);
  });

  it("observes AbortController instead of consuming later events", async () => {
    const controller = new AbortController();
    let capturedSignal: AbortSignal | null = null;
    const fetcher = vi.fn(async (
      _url: RequestInfo | URL,
      init?: RequestInit,
    ) => {
      capturedSignal = init?.signal as AbortSignal;
      return streamResponse([
        'event: token\ndata: {"content":"第一段"}\n\n',
        'event: token\ndata: {"content":"不应消费"}\n\n',
      ]);
    });
    const tokens: string[] = [];

    await expect(
      streamChat(
        { question: "问题", history: [] },
        {
          onToken: (content) => {
            tokens.push(content);
            controller.abort();
          },
        },
        { fetcher, signal: controller.signal },
      ),
    ).rejects.toMatchObject({ name: "AbortError" });

    expect(capturedSignal).toBe(controller.signal);
    expect(tokens).toEqual(["第一段"]);
  });
});
