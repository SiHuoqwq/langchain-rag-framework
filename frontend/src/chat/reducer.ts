import type {
  AssistantChatMessage,
  ConversationState,
  EvidenceSource,
  UserChatMessage,
} from "./types";

export type ConversationAction =
  | {
      type: "start_exchange";
      user: UserChatMessage;
      assistant: AssistantChatMessage;
    }
  | {
      type: "append_token";
      assistantId: string;
      content: string;
    }
  | {
      type: "attach_sources";
      assistantId: string;
      sources: EvidenceSource[];
    }
  | {
      type: "set_stage";
      assistantId: string;
      stage: string;
    }
  | {
      type: "finish";
      assistantId: string;
      refused: boolean;
      elapsedMs: number;
    }
  | {
      type: "fail";
      assistantId: string;
      message: string;
    }
  | {
      type: "stop";
      assistantId: string;
    }
  | {
      type: "select_assistant";
      assistantId: string;
    }
  | {
      type: "select_source";
      assistantId: string;
      sourceId: string;
    }
  | { type: "clear" };

export function emptyConversationState(): ConversationState {
  return {
    version: 1,
    messages: [],
    selectedAssistantId: null,
    selectedSourceId: null,
  };
}

export function conversationReducer(
  state: ConversationState,
  action: ConversationAction,
): ConversationState {
  switch (action.type) {
    case "start_exchange":
      return {
        ...state,
        messages: [...state.messages, action.user, action.assistant],
        selectedAssistantId: action.assistant.id,
        selectedSourceId: null,
      };
    case "append_token":
      return updateAssistant(state, action.assistantId, (message) => ({
        ...message,
        answer: message.answer + action.content,
      }));
    case "attach_sources":
      return {
        ...updateAssistant(state, action.assistantId, (message) => ({
          ...message,
          sources: action.sources.map((source) => ({ ...source })),
        })),
        selectedAssistantId: action.assistantId,
        selectedSourceId: action.sources[0]?.id ?? null,
      };
    case "set_stage":
      return updateAssistant(state, action.assistantId, (message) => ({
        ...message,
        stage: action.stage,
      }));
    case "finish":
      return updateAssistant(state, action.assistantId, (message) => ({
        ...message,
        refused: action.refused,
        elapsedMs: action.elapsedMs,
        status: action.refused ? "refused" : "complete",
        stage: undefined,
      }));
    case "fail":
      return updateAssistant(state, action.assistantId, (message) => ({
        ...message,
        status: "error",
        errorMessage: action.message,
        stage: undefined,
      }));
    case "stop":
      return updateAssistant(state, action.assistantId, (message) => ({
        ...message,
        status: "stopped",
        stage: undefined,
      }));
    case "select_assistant": {
      const assistant = state.messages.find(
        (message): message is AssistantChatMessage =>
          message.role === "assistant" &&
          message.id === action.assistantId,
      );
      if (!assistant) {
        return state;
      }
      return {
        ...state,
        selectedAssistantId: assistant.id,
        selectedSourceId: assistant.sources[0]?.id ?? null,
      };
    }
    case "select_source":
      return {
        ...state,
        selectedAssistantId: action.assistantId,
        selectedSourceId: action.sourceId,
      };
    case "clear":
      return emptyConversationState();
  }
}

function updateAssistant(
  state: ConversationState,
  assistantId: string,
  update: (message: AssistantChatMessage) => AssistantChatMessage,
): ConversationState {
  return {
    ...state,
    messages: state.messages.map((message) =>
      message.role === "assistant" && message.id === assistantId
        ? update(message)
        : message,
    ),
  };
}
