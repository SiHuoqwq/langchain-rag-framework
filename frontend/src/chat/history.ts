import type { ChatHistoryItem, ChatMessage } from "./types";

export const MAX_HISTORY_MESSAGES = 6;
export const MAX_HISTORY_TURNS = 3;
export const MAX_HISTORY_ITEM_CHARS = 1000;

export function buildChatHistory(
  messages: ChatMessage[],
): ChatHistoryItem[] {
  const turns: [ChatHistoryItem, ChatHistoryItem][] = [];

  for (let index = 0; index < messages.length - 1; index += 1) {
    const user = messages[index];
    const assistant = messages[index + 1];
    if (user.role !== "user" || assistant.role !== "assistant") {
      continue;
    }
    if (!["complete", "refused"].includes(assistant.status)) {
      continue;
    }
    const question = boundContent(user.content);
    const answer = boundContent(assistant.answer);
    if (!question || !answer) {
      continue;
    }
    turns.push([
      { role: "user", content: question },
      { role: "assistant", content: answer },
    ]);
    index += 1;
  }

  return turns
    .slice(-MAX_HISTORY_TURNS)
    .flat()
    .slice(-MAX_HISTORY_MESSAGES);
}

function boundContent(content: string): string {
  return content.trim().slice(0, MAX_HISTORY_ITEM_CHARS);
}
