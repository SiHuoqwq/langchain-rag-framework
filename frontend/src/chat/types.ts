export type AssistantStatus =
  | "streaming"
  | "complete"
  | "refused"
  | "error"
  | "stopped";

export interface EvidenceSource {
  id: string;
  documentKey: string | null;
  fileName: string;
  page: number | null;
  chunkIndex: number | null;
  startIndex: number | null;
  excerpt: string;
  usedInPrompt: boolean;
  distance: number | null;
}

export interface UserChatMessage {
  id: string;
  role: "user";
  content: string;
  createdAt: string;
}

export interface AssistantChatMessage {
  id: string;
  role: "assistant";
  answer: string;
  sources: EvidenceSource[];
  refused: boolean;
  elapsedMs: number | null;
  status: AssistantStatus;
  createdAt: string;
  errorMessage?: string;
  stage?: string;
}

export type ChatMessage = UserChatMessage | AssistantChatMessage;

export interface ConversationState {
  version: 1;
  messages: ChatMessage[];
  selectedAssistantId: string | null;
  selectedSourceId: string | null;
}

export interface ChatHistoryItem {
  role: "user" | "assistant";
  content: string;
}

export interface ChatStreamRequest {
  question: string;
  history: ChatHistoryItem[];
  retrieval_mode?: "similarity" | "mmr";
  top_k?: number;
}

export interface ChatStreamHandlers {
  onStatus?: (stage: string) => void;
  onToken?: (content: string) => void;
  onSources?: (sources: EvidenceSource[]) => void;
  onDone?: (result: { refused: boolean; elapsedMs: number }) => void;
}
