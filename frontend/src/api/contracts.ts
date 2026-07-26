export interface ServiceComponentHealth {
  status: string;
  model?: string;
  dimension?: number | null;
  collection?: string;
  document_count?: number;
  chunk_count?: number;
}

export interface HealthResponse {
  status: string;
  embedding: ServiceComponentHealth;
  vector_store: ServiceComponentHealth;
  llm: ServiceComponentHealth;
}

export interface ApiDocument {
  document_key: string;
  original_filename: string;
  file_type: string;
  file_size: number | null;
  chunk_count: number;
  created_at: string;
  updated_at: string;
  status: string;
}

export interface DocumentListResponse {
  documents: ApiDocument[];
  count: number;
}

export interface UploadDocumentResponse {
  success: boolean;
  document: ApiDocument;
}

export interface DeleteDocumentResponse {
  success: boolean;
  document_key: string;
  deleted_chunk_count: number;
  deleted_file_count: number;
}

export interface PublicConfigResponse {
  retrieval_mode: "similarity" | "mmr";
  top_k: number;
  chunk_size: number;
  chunk_overlap: number;
  context_budget: number;
  max_cosine_distance: number | null;
  supported_file_types: string[];
  max_upload_size: number;
}
