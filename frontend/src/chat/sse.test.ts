import { describe, expect, it } from "vitest";

import { SafeSseParseError, SseParser } from "./sse";

describe("SseParser", () => {
  it("parses one event split across arbitrary network chunks", () => {
    const parser = new SseParser();

    expect(parser.push('event: token\nda')).toEqual([]);
    expect(parser.push('ta: {"content":"根')).toEqual([]);
    expect(parser.push('据"}\n\n')).toEqual([
      {
        event: "token",
        data: { content: "根据" },
      },
    ]);
  });

  it("preserves CRLF boundaries when the carriage return is split", () => {
    const parser = new SseParser();

    expect(parser.push("event: token\r")).toEqual([]);
    expect(parser.push('\ndata: {"content":"安全"}\r\n\r')).toEqual([]);
    expect(parser.push("\n")).toEqual([
      {
        event: "token",
        data: { content: "安全" },
      },
    ]);
  });

  it("parses multiple events delivered in one network chunk", () => {
    const parser = new SseParser();

    expect(
      parser.push(
        'event: status\ndata: {"stage":"retrieving"}\n\n' +
          'event: done\ndata: {"refused":false,"elapsed_ms":25}\n\n',
      ),
    ).toEqual([
      {
        event: "status",
        data: { stage: "retrieving" },
      },
      {
        event: "done",
        data: { refused: false, elapsed_ms: 25 },
      },
    ]);
  });

  it("returns a safe parse error without echoing malformed data", () => {
    const parser = new SseParser();

    expect(() =>
      parser.push(
        'event: token\ndata: {"secret":"sk-should-not-escape"\n\n',
      ),
    ).toThrow(SafeSseParseError);

    try {
      parser.push(
        'event: token\ndata: {"secret":"sk-should-not-escape"\n\n',
      );
    } catch (error) {
      expect(String(error)).not.toContain("sk-should-not-escape");
    }
  });
});
