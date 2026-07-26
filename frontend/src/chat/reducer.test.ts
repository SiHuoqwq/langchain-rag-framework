import { describe, expect, it } from "vitest";

import {
  conversationReducer,
  emptyConversationState,
} from "./reducer";
import type {
  AssistantChatMessage,
  ConversationState,
  EvidenceSource,
  UserChatMessage,
} from "./types";

const user: UserChatMessage = {
  id: "u-new",
  role: "user",
  content: "那它有什么限制？",
  createdAt: "2026-07-27T08:00:00.000Z",
};
const assistant: AssistantChatMessage = {
  id: "a-new",
  role: "assistant",
  answer: "",
  sources: [],
  refused: false,
  elapsedMs: null,
  status: "streaming",
  createdAt: "2026-07-27T08:00:01.000Z",
};
const source: EvidenceSource = {
  id: "S1",
  documentKey: "uploads/guide.md",
  fileName: "guide.md",
  page: 2,
  chunkIndex: 3,
  startIndex: 42,
  excerpt: "当前轮次检索到的证据。",
  usedInPrompt: true,
  distance: 0.12,
};

describe("conversationReducer", () => {
  it("streams tokens and sources into the matching assistant snapshot", () => {
    let state = conversationReducer(emptyConversationState(), {
      type: "start_exchange",
      user,
      assistant,
    });
    state = conversationReducer(state, {
      type: "append_token",
      assistantId: "a-new",
      content: "根据",
    });
    const incomingSources = [source];
    state = conversationReducer(state, {
      type: "attach_sources",
      assistantId: "a-new",
      sources: incomingSources,
    });
    state = conversationReducer(state, {
      type: "finish",
      assistantId: "a-new",
      refused: false,
      elapsedMs: 120,
    });

    const answer = state.messages[1] as AssistantChatMessage;
    expect(answer.answer).toBe("根据");
    expect(answer.sources).toEqual([source]);
    expect(answer.sources).not.toBe(incomingSources);
    expect(answer.status).toBe("complete");
    expect(state.selectedAssistantId).toBe("a-new");
  });

  it("keeps old answer sources independent and selectable", () => {
    const oldAssistant: AssistantChatMessage = {
      ...assistant,
      id: "a-old",
      answer: "旧回答",
      status: "complete",
      sources: [{ ...source, id: "S2" }],
    };
    let state: ConversationState = {
      ...emptyConversationState(),
      messages: [user, oldAssistant, { ...user, id: "u-newer" }, assistant],
      selectedAssistantId: "a-new",
    };

    state = conversationReducer(state, {
      type: "attach_sources",
      assistantId: "a-new",
      sources: [source],
    });
    state = conversationReducer(state, {
      type: "select_source",
      assistantId: "a-old",
      sourceId: "S2",
    });

    const oldSnapshot = state.messages[1] as AssistantChatMessage;
    const newSnapshot = state.messages[3] as AssistantChatMessage;
    expect(oldSnapshot.sources[0].id).toBe("S2");
    expect(newSnapshot.sources[0].id).toBe("S1");
    expect(state.selectedAssistantId).toBe("a-old");
    expect(state.selectedSourceId).toBe("S2");
  });

  it("marks only the current assistant as error or stopped", () => {
    const prior: AssistantChatMessage = {
      ...assistant,
      id: "a-prior",
      answer: "稳定的旧回答",
      status: "complete",
    };
    let state: ConversationState = {
      ...emptyConversationState(),
      messages: [user, prior, { ...user, id: "u-current" }, assistant],
    };

    state = conversationReducer(state, {
      type: "fail",
      assistantId: "a-new",
      message: "问答服务暂时不可用。",
    });

    expect((state.messages[1] as AssistantChatMessage).status).toBe(
      "complete",
    );
    expect((state.messages[3] as AssistantChatMessage).status).toBe("error");
  });
});
