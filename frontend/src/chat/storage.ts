import { emptyConversationState } from "./reducer";
import type {
  AssistantChatMessage,
  ChatMessage,
  ConversationState,
  EvidenceSource,
  UserChatMessage,
} from "./types";

export const CHAT_STORAGE_KEY = "rag-workbench.conversation.v1";

export function loadConversationState(
  storage: Storage = sessionStorage,
): ConversationState | null {
  let raw: string | null;
  try {
    raw = storage.getItem(CHAT_STORAGE_KEY);
  } catch {
    return emptyConversationState();
  }
  if (raw === null) {
    return null;
  }
  let value: unknown;
  try {
    value = JSON.parse(raw);
  } catch {
    safelyRemove(storage);
    return emptyConversationState();
  }
  if (!isConversationState(value)) {
    safelyRemove(storage);
    return emptyConversationState();
  }
  const sanitized = sanitizeConversationState(value);
  try {
    storage.setItem(CHAT_STORAGE_KEY, JSON.stringify(sanitized));
  } catch {
    // Sanitized in-memory state is still safe to use.
  }
  return sanitized;
}

export function saveConversationState(
  state: ConversationState,
  storage: Storage = sessionStorage,
): void {
  if (
    state.messages.some(
      (message) =>
        message.role === "assistant" && message.status === "streaming",
    )
  ) {
    return;
  }
  try {
    storage.setItem(CHAT_STORAGE_KEY, JSON.stringify(state));
  } catch {
    // Storage can be disabled or full; in-memory conversation still works.
  }
}

function isConversationState(value: unknown): value is ConversationState {
  if (!isRecord(value) || value.version !== 1) {
    return false;
  }
  if (!Array.isArray(value.messages) || !value.messages.every(isMessage)) {
    return false;
  }
  return (
    isNullableString(value.selectedAssistantId) &&
    isNullableString(value.selectedSourceId)
  );
}

function sanitizeConversationState(
  state: ConversationState,
): ConversationState {
  return {
    version: 1,
    messages: state.messages.map((message) =>
      message.role === "user"
        ? {
            id: message.id,
            role: "user",
            content: message.content,
            createdAt: message.createdAt,
          }
        : {
            id: message.id,
            role: "assistant",
            answer: message.answer,
            sources: message.sources.map((source) => ({
              id: source.id,
              documentKey: source.documentKey,
              fileName: source.fileName,
              page: source.page,
              chunkIndex: source.chunkIndex,
              startIndex: source.startIndex,
              excerpt: source.excerpt,
              usedInPrompt: source.usedInPrompt,
              distance: source.distance,
            })),
            refused: message.refused,
            elapsedMs: message.elapsedMs,
            status: message.status,
            createdAt: message.createdAt,
            ...(message.errorMessage === undefined
              ? {}
              : { errorMessage: message.errorMessage }),
            ...(message.stage === undefined
              ? {}
              : { stage: message.stage }),
          },
    ),
    selectedAssistantId: state.selectedAssistantId,
    selectedSourceId: state.selectedSourceId,
  };
}

function isMessage(value: unknown): value is ChatMessage {
  if (!isRecord(value) || typeof value.id !== "string") {
    return false;
  }
  if (
    typeof value.createdAt !== "string" ||
    !Number.isFinite(Date.parse(value.createdAt))
  ) {
    return false;
  }
  return value.role === "user"
    ? isUserMessage(value)
    : value.role === "assistant" && isAssistantMessage(value);
}

function isUserMessage(value: Record<string, unknown>): boolean {
  return typeof value.content === "string";
}

function isAssistantMessage(
  value: Record<string, unknown>,
): boolean {
  return (
    typeof value.answer === "string" &&
    Array.isArray(value.sources) &&
    value.sources.every(isEvidenceSource) &&
    typeof value.refused === "boolean" &&
    (value.elapsedMs === null || typeof value.elapsedMs === "number") &&
    ["complete", "refused", "error", "stopped"].includes(
      String(value.status),
    ) &&
    (value.errorMessage === undefined ||
      typeof value.errorMessage === "string") &&
    (value.stage === undefined || typeof value.stage === "string")
  );
}

function isEvidenceSource(value: unknown): value is EvidenceSource {
  return (
    isRecord(value) &&
    typeof value.id === "string" &&
    isNullableString(value.documentKey) &&
    typeof value.fileName === "string" &&
    isNullableNumber(value.page) &&
    isNullableNumber(value.chunkIndex) &&
    isNullableNumber(value.startIndex) &&
    typeof value.excerpt === "string" &&
    typeof value.usedInPrompt === "boolean" &&
    isNullableNumber(value.distance)
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isNullableString(value: unknown): value is string | null {
  return value === null || typeof value === "string";
}

function isNullableNumber(value: unknown): value is number | null {
  return value === null || (typeof value === "number" && Number.isFinite(value));
}

function safelyRemove(storage: Storage): void {
  try {
    storage.removeItem(CHAT_STORAGE_KEY);
  } catch {
    // Storage access can be blocked; fall back to in-memory state.
  }
}
