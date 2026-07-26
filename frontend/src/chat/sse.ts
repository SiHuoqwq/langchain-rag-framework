export interface ParsedSseEvent {
  event: string;
  data: unknown;
}

export class SafeSseParseError extends Error {
  constructor() {
    super("流式响应格式无效，请稍后重试。");
    this.name = "SafeSseParseError";
  }
}

export class SseParser {
  private buffer = "";

  push(chunk: string): ParsedSseEvent[] {
    this.buffer += chunk;
    const events: ParsedSseEvent[] = [];

    let boundary = findEventBoundary(this.buffer);
    while (boundary) {
      const block = this.buffer.slice(0, boundary.index);
      this.buffer = this.buffer.slice(
        boundary.index + boundary.length,
      );
      if (block.trim()) {
        events.push(parseEventBlock(block));
      }
      boundary = findEventBoundary(this.buffer);
    }
    return events;
  }

  finish(): ParsedSseEvent[] {
    if (!this.buffer.trim()) {
      this.buffer = "";
      return [];
    }
    const final = parseEventBlock(this.buffer);
    this.buffer = "";
    return [final];
  }
}

function parseEventBlock(block: string): ParsedSseEvent {
  let event = "message";
  const dataLines: string[] = [];
  const normalizedBlock = block
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n");
  for (const line of normalizedBlock.split("\n")) {
    if (!line || line.startsWith(":")) {
      continue;
    }
    const colon = line.indexOf(":");
    const field = colon >= 0 ? line.slice(0, colon) : line;
    const rawValue = colon >= 0 ? line.slice(colon + 1) : "";
    const value = rawValue.startsWith(" ")
      ? rawValue.slice(1)
      : rawValue;
    if (field === "event") {
      event = value;
    } else if (field === "data") {
      dataLines.push(value);
    }
  }
  if (dataLines.length === 0) {
    throw new SafeSseParseError();
  }
  try {
    return {
      event,
      data: JSON.parse(dataLines.join("\n")) as unknown,
    };
  } catch {
    throw new SafeSseParseError();
  }
}

function findEventBoundary(
  buffer: string,
): { index: number; length: number } | null {
  const match = /\r\n\r\n|\n\n|\r\r/.exec(buffer);
  if (!match || match.index === undefined) {
    return null;
  }
  return { index: match.index, length: match[0].length };
}
