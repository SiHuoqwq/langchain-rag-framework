import {
  useCallback,
  useEffect,
  useMemo,
  useReducer,
  useRef,
} from "react";

import { streamChat } from "./client";
import { buildChatHistory } from "./history";
import {
  conversationReducer,
} from "./reducer";
import {
  loadConversationState,
  saveConversationState,
} from "./storage";
import type {
  AssistantChatMessage,
  ConversationState,
  UserChatMessage,
} from "./types";

const SAFE_STREAM_ERROR = "问答服务暂时不可用，请稍后重试。";

interface ConversationRequestOptions {
  retrievalMode?: "similarity" | "mmr";
  topK?: number;
}

export function useConversation(
  initialState: ConversationState,
  requestOptions: ConversationRequestOptions = {},
) {
  const [state, dispatch] = useReducer(
    conversationReducer,
    initialState,
    (fallback) => loadConversationState() ?? fallback,
  );
  const stateRef = useRef(state);
  const controllerRef = useRef<AbortController | null>(null);
  const activeAssistantIdRef = useRef<string | null>(null);
  const requestOptionsRef = useRef(requestOptions);

  useEffect(() => {
    stateRef.current = state;
    saveConversationState(state);
  }, [state]);

  useEffect(() => {
    requestOptionsRef.current = requestOptions;
  }, [requestOptions]);

  useEffect(
    () => () => {
      controllerRef.current?.abort();
      controllerRef.current = null;
      activeAssistantIdRef.current = null;
    },
    [],
  );

  const isGenerating = state.messages.some(
    (message) =>
      message.role === "assistant" && message.status === "streaming",
  );

  const selectedAssistant = useMemo(
    () =>
      state.messages.find(
        (message): message is AssistantChatMessage =>
          message.role === "assistant" &&
          message.id === state.selectedAssistantId,
      ) ?? null,
    [state.messages, state.selectedAssistantId],
  );

  const send = useCallback(async (rawQuestion: string) => {
    const question = rawQuestion.trim();
    if (!question || controllerRef.current) {
      return;
    }
    const now = new Date().toISOString();
    const user: UserChatMessage = {
      id: createId("user"),
      role: "user",
      content: question,
      createdAt: now,
    };
    const assistant: AssistantChatMessage = {
      id: createId("assistant"),
      role: "assistant",
      answer: "",
      sources: [],
      refused: false,
      elapsedMs: null,
      status: "streaming",
      stage: "retrieving",
      createdAt: now,
    };
    const history = buildChatHistory(stateRef.current.messages);
    const controller = new AbortController();
    controllerRef.current = controller;
    activeAssistantIdRef.current = assistant.id;
    dispatch({ type: "start_exchange", user, assistant });

    try {
      await streamChat(
        {
          question,
          history,
          retrieval_mode: requestOptionsRef.current.retrievalMode,
          top_k: requestOptionsRef.current.topK,
        },
        {
          onStatus: (stage) =>
            dispatch({
              type: "set_stage",
              assistantId: assistant.id,
              stage,
            }),
          onToken: (content) =>
            dispatch({
              type: "append_token",
              assistantId: assistant.id,
              content,
            }),
          onSources: (sources) =>
            dispatch({
              type: "attach_sources",
              assistantId: assistant.id,
              sources,
            }),
          onDone: ({ refused, elapsedMs }) =>
            dispatch({
              type: "finish",
              assistantId: assistant.id,
              refused,
              elapsedMs,
            }),
        },
        { signal: controller.signal },
      );
    } catch (error) {
      if (isAbortError(error) || controller.signal.aborted) {
        dispatch({ type: "stop", assistantId: assistant.id });
      } else {
        dispatch({
          type: "fail",
          assistantId: assistant.id,
          message: SAFE_STREAM_ERROR,
        });
      }
    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null;
        activeAssistantIdRef.current = null;
      }
    }
  }, []);

  const stop = useCallback(() => {
    const assistantId = activeAssistantIdRef.current;
    controllerRef.current?.abort();
    if (assistantId) {
      dispatch({ type: "stop", assistantId });
    }
  }, []);

  const clear = useCallback(() => {
    controllerRef.current?.abort();
    controllerRef.current = null;
    activeAssistantIdRef.current = null;
    dispatch({ type: "clear" });
  }, []);

  return {
    state,
    selectedAssistant,
    isGenerating,
    send,
    stop,
    clear,
    selectAssistant: (assistantId: string) =>
      dispatch({ type: "select_assistant", assistantId }),
    selectSource: (assistantId: string, sourceId: string) =>
      dispatch({ type: "select_source", assistantId, sourceId }),
    startNewConversation: clear,
  };
}

function createId(prefix: string): string {
  const randomId =
    typeof crypto !== "undefined" && "randomUUID" in crypto
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  return `${prefix}-${randomId}`;
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}
