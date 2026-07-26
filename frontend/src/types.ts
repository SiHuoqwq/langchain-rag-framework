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

export interface EvidenceSource {
  id: "S1" | "S2" | "S3";
  fileName: string;
  location: string;
  chunkLabel: string;
  excerpt: string;
  usedInPrompt: boolean;
  relevance: string;
}

export interface AnswerSection {
  title: string;
  paragraphs?: string[];
  points?: string[];
  citations?: EvidenceSource["id"][];
}
