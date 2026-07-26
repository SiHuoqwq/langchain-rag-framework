import { describe, expect, it } from "vitest";

import { buildChatHistory } from "./history";
import type { ChatMessage } from "./types";

const messages: ChatMessage[] = [
  {
    id: "u1",
    role: "user",
    content: "第一轮问题",
    createdAt: "2026-07-27T08:00:00.000Z",
  },
  {
    id: "a1",
    role: "assistant",
    answer: "第一轮回答",
    sources: [],
    refused: false,
    elapsedMs: 100,
    status: "complete",
    createdAt: "2026-07-27T08:00:01.000Z",
  },
  {
    id: "u2",
    role: "user",
    content: "第二轮问题",
    createdAt: "2026-07-27T08:01:00.000Z",
  },
  {
    id: "a2",
    role: "assistant",
    answer: "第二轮错误中包含的文本",
    sources: [],
    refused: false,
    elapsedMs: null,
    status: "error",
    errorMessage: "请求失败",
    createdAt: "2026-07-27T08:01:01.000Z",
  },
  {
    id: "u3",
    role: "user",
    content: "第三轮问题",
    createdAt: "2026-07-27T08:02:00.000Z",
  },
  {
    id: "a3",
    role: "assistant",
    answer: "尚未完成",
    sources: [],
    refused: false,
    elapsedMs: null,
    status: "streaming",
    createdAt: "2026-07-27T08:02:01.000Z",
  },
  {
    id: "u4",
    role: "user",
    content: "第四轮问题",
    createdAt: "2026-07-27T08:03:00.000Z",
  },
  {
    id: "a4",
    role: "assistant",
    answer: "第四轮回答",
    sources: [
      {
        id: "S1",
        documentKey: "uploads/private.md",
        fileName: "private.md",
        page: 1,
        chunkIndex: 2,
        startIndex: 20,
        excerpt: "来源正文不应进入下一轮历史",
        usedInPrompt: true,
        distance: 0.1,
      },
    ],
    refused: false,
    elapsedMs: 120,
    status: "complete",
    createdAt: "2026-07-27T08:03:01.000Z",
  },
];

describe("buildChatHistory", () => {
  it("sends only completed user-assistant pairs without source data", () => {
    expect(buildChatHistory(messages)).toEqual([
      { role: "user", content: "第一轮问题" },
      { role: "assistant", content: "第一轮回答" },
      { role: "user", content: "第四轮问题" },
      { role: "assistant", content: "第四轮回答" },
    ]);
  });

  it("keeps only the latest three complete turns and six messages", () => {
    const completeMessages: ChatMessage[] = Array.from(
      { length: 4 },
      (_, index) => [
        {
          id: `u${index}`,
          role: "user" as const,
          content: `问题 ${index}`,
          createdAt: "2026-07-27T08:00:00.000Z",
        },
        {
          id: `a${index}`,
          role: "assistant" as const,
          answer: `回答 ${index}`,
          sources: [],
          refused: false,
          elapsedMs: 10,
          status: "complete" as const,
          createdAt: "2026-07-27T08:00:01.000Z",
        },
      ],
    ).flat();

    expect(buildChatHistory(completeMessages)).toEqual([
      { role: "user", content: "问题 1" },
      { role: "assistant", content: "回答 1" },
      { role: "user", content: "问题 2" },
      { role: "assistant", content: "回答 2" },
      { role: "user", content: "问题 3" },
      { role: "assistant", content: "回答 3" },
    ]);
  });

  it("bounds every history content item before transport", () => {
    const longMessages: ChatMessage[] = [
      {
        id: "u-long",
        role: "user",
        content: "甲".repeat(1400),
        createdAt: "2026-07-27T08:00:00.000Z",
      },
      {
        id: "a-long",
        role: "assistant",
        answer: "乙".repeat(1400),
        sources: [],
        refused: false,
        elapsedMs: 10,
        status: "complete",
        createdAt: "2026-07-27T08:00:01.000Z",
      },
    ];

    const history = buildChatHistory(longMessages);

    expect(history).toHaveLength(2);
    expect(history[0].content).toHaveLength(1000);
    expect(history[1].content).toHaveLength(1000);
  });
});
