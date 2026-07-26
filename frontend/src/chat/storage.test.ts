import { beforeEach, describe, expect, it } from "vitest";

import {
  CHAT_STORAGE_KEY,
  loadConversationState,
  saveConversationState,
} from "./storage";
import {
  emptyConversationState,
} from "./reducer";
import type { ConversationState } from "./types";

describe("conversation sessionStorage", () => {
  beforeEach(() => {
    sessionStorage.clear();
  });

  it("restores completed messages and current evidence selection", () => {
    const state: ConversationState = {
      version: 1,
      messages: [
        {
          id: "u1",
          role: "user",
          content: "什么是 Chunk Overlap？",
          createdAt: "2026-07-27T08:00:00.000Z",
        },
        {
          id: "a1",
          role: "assistant",
          answer: "它是相邻文本块间保留的重复内容。[S1]",
          sources: [
            {
              id: "S1",
              documentKey: "uploads/guide.md",
              fileName: "guide.md",
              page: 1,
              chunkIndex: 0,
              startIndex: 0,
              excerpt: "安全的来源摘录",
              usedInPrompt: true,
              distance: 0.1,
            },
          ],
          refused: false,
          elapsedMs: 88,
          status: "complete",
          createdAt: "2026-07-27T08:00:01.000Z",
        },
      ],
      selectedAssistantId: "a1",
      selectedSourceId: "S1",
    };

    saveConversationState(state);

    expect(loadConversationState()).toEqual(state);
  });

  it("does not replace stable storage with a streaming temporary state", () => {
    const stable = emptyConversationState();
    saveConversationState(stable);
    const streaming: ConversationState = {
      ...stable,
      messages: [
        {
          id: "a-stream",
          role: "assistant",
          answer: "半截",
          sources: [],
          refused: false,
          elapsedMs: null,
          status: "streaming",
          createdAt: "2026-07-27T08:00:00.000Z",
        },
      ],
    };

    saveConversationState(streaming);

    expect(loadConversationState()).toEqual(stable);
  });

  it("clears corrupted or incompatible data and returns an empty state", () => {
    sessionStorage.setItem(
      CHAT_STORAGE_KEY,
      '{"version":999,"messages":"not-an-array","secret":"do-not-echo"}',
    );

    expect(loadConversationState()).toEqual(emptyConversationState());
    expect(sessionStorage.getItem(CHAT_STORAGE_KEY)).toBeNull();
  });

  it("does not retain unknown fields from browser storage", () => {
    sessionStorage.setItem(
      CHAT_STORAGE_KEY,
      JSON.stringify({
        version: 1,
        selectedAssistantId: null,
        selectedSourceId: null,
        privateServerPath: "D:/private",
        messages: [
          {
            id: "u1",
            role: "user",
            content: "问题",
            createdAt: "2026-07-27T08:00:00.000Z",
            metadata: { secret: "must-not-persist" },
          },
        ],
      }),
    );

    expect(loadConversationState()).toEqual({
      version: 1,
      messages: [
        {
          id: "u1",
          role: "user",
          content: "问题",
          createdAt: "2026-07-27T08:00:00.000Z",
        },
      ],
      selectedAssistantId: null,
      selectedSourceId: null,
    });
    expect(sessionStorage.getItem(CHAT_STORAGE_KEY)).not.toContain(
      "must-not-persist",
    );
    expect(sessionStorage.getItem(CHAT_STORAGE_KEY)).not.toContain(
      "D:/private",
    );
  });

  it("does not break the chat when browser storage quota is unavailable", () => {
    const unavailableStorage = {
      setItem() {
        throw new DOMException("quota detail", "QuotaExceededError");
      },
    } as unknown as Storage;

    expect(() =>
      saveConversationState(
        emptyConversationState(),
        unavailableStorage,
      ),
    ).not.toThrow();
  });
});
