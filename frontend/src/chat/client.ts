import { SafeSseParseError, SseParser } from "./sse";
import {
  apiErrorFromResponse,
  apiUrl,
} from "../api/client";
import type {
  ChatStreamHandlers,
  ChatStreamRequest,
  EvidenceSource,
} from "./types";

type Fetcher = (
  input: RequestInfo | URL,
  init?: RequestInit,
) => Promise<Response>;

interface StreamChatOptions {
  signal?: AbortSignal;
  fetcher?: Fetcher;
  apiBaseUrl?: string;
}

export class SafeChatError extends Error {
  constructor(message = "问答服务暂时不可用，请稍后重试。") {
    super(message);
    this.name = "SafeChatError";
  }
}

export async function streamChat(
  request: ChatStreamRequest,
  handlers: ChatStreamHandlers,
  options: StreamChatOptions = {},
): Promise<void> {
  const fetcher = options.fetcher ?? fetch;
  const response = await fetcher(apiUrl("/api/chat/stream", options.apiBaseUrl), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal: options.signal,
  });

  if (!response.ok) {
    const error = await apiErrorFromResponse(response);
    throw new SafeChatError(error.message);
  }
  if (
    !response.headers
      .get("content-type")
      ?.toLowerCase()
      .startsWith("text/event-stream")
  ) {
    throw new SafeChatError("服务返回了无效的流式响应。");
  }
  if (!response.body) {
    throw new SafeChatError("浏览器无法读取流式响应。");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parser = new SseParser();
  let doneSeen = false;
  try {
    while (true) {
      throwIfAborted(options.signal);
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      const events = parser.push(decoder.decode(value, { stream: true }));
      for (const event of events) {
        doneSeen = dispatchEvent(event.event, event.data, handlers) || doneSeen;
        throwIfAborted(options.signal);
      }
    }
    const trailing = parser.push(decoder.decode());
    for (const event of [...trailing, ...parser.finish()]) {
      doneSeen = dispatchEvent(event.event, event.data, handlers) || doneSeen;
      throwIfAborted(options.signal);
    }
  } catch (error) {
    if (error instanceof SafeSseParseError) {
      throw new SafeChatError(error.message);
    }
    throw error;
  } finally {
    reader.releaseLock();
  }

  if (!doneSeen) {
    throw new SafeChatError("流式回答未正常完成，请重试。");
  }
}

function dispatchEvent(
  event: string,
  data: unknown,
  handlers: ChatStreamHandlers,
): boolean {
  const record = requireRecord(data);
  if (event === "status") {
    if (typeof record.stage !== "string") {
      throw new SafeChatError("流式状态格式无效。");
    }
    handlers.onStatus?.(record.stage);
  } else if (event === "token") {
    if (typeof record.content !== "string") {
      throw new SafeChatError("流式内容格式无效。");
    }
    handlers.onToken?.(record.content);
  } else if (event === "sources") {
    if (!Array.isArray(record.sources)) {
      throw new SafeChatError("来源数据格式无效。");
    }
    handlers.onSources?.(record.sources.map(mapSource));
  } else if (event === "done") {
    if (
      typeof record.refused !== "boolean" ||
      typeof record.elapsed_ms !== "number"
    ) {
      throw new SafeChatError("完成事件格式无效。");
    }
    handlers.onDone?.({
      refused: record.refused,
      elapsedMs: record.elapsed_ms,
    });
    return true;
  } else if (event === "error") {
    throw new SafeChatError();
  }
  return false;
}

function mapSource(value: unknown): EvidenceSource {
  const source = requireRecord(value);
  if (
    typeof source.source_id !== "string" ||
    typeof source.filename !== "string" ||
    typeof source.content !== "string" ||
    typeof source.used_in_prompt !== "boolean"
  ) {
    throw new SafeChatError("来源数据格式无效。");
  }
  return {
    id: source.source_id,
    documentKey: nullableString(source.document_key),
    fileName: source.filename,
    page: nullableNumber(source.page),
    chunkIndex: nullableNumber(source.chunk_index),
    startIndex: nullableNumber(source.start_index),
    excerpt: source.content,
    usedInPrompt: source.used_in_prompt,
    distance: nullableNumber(source.distance),
  };
}

function requireRecord(value: unknown): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new SafeChatError("流式响应格式无效。");
  }
  return value as Record<string, unknown>;
}

function nullableString(value: unknown): string | null {
  if (value === null || value === undefined) {
    return null;
  }
  if (typeof value !== "string") {
    throw new SafeChatError("来源数据格式无效。");
  }
  return value;
}

function nullableNumber(value: unknown): number | null {
  if (value === null || value === undefined) {
    return null;
  }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new SafeChatError("来源数据格式无效。");
  }
  return value;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new DOMException("The operation was aborted.", "AbortError");
  }
}
