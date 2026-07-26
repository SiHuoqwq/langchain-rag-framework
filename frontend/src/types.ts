export type DocumentType = "PDF" | "MD" | "TXT";

export interface SystemStatus {
  state: "online";
  label: string;
  knowledgeBase: string;
  documentCount: number;
  chunkCount: number;
  model: string;
}

export interface KnowledgeStats {
  indexedSize: string;
  embeddingModel: string;
  lastIndexedAt: string;
}

export interface KnowledgeDocument {
  id: string;
  name: string;
  type: DocumentType;
  chunkCount: number;
  updatedAt: string;
  size: string;
}

export type { EvidenceSource } from "./chat/types";
