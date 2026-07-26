import { ApiClientError } from "./client";
import type {
  ApiDocument,
  DeleteDocumentResponse,
  DocumentListResponse,
  HealthResponse,
  PublicConfigResponse,
  ServiceComponentHealth,
  UploadDocumentResponse,
} from "./contracts";

export function parseHealth(value: unknown): HealthResponse {
  const record = asRecord(value);
  return {
    status: asString(record.status),
    embedding: parseComponent(record.embedding),
    vector_store: parseComponent(record.vector_store),
    llm: parseComponent(record.llm),
  };
}

export function parseDocuments(value: unknown): DocumentListResponse {
  const record = asRecord(value);
  if (!Array.isArray(record.documents)) invalid();
  const documents = record.documents.map(parseDocument);
  const count = asNumber(record.count);
  if (!Number.isInteger(count) || count < 0) invalid();
  return { documents, count };
}

export function parseUpload(value: unknown): UploadDocumentResponse {
  const record = asRecord(value);
  return {
    success: asBoolean(record.success),
    document: parseDocument(record.document),
  };
}

export function parseDelete(value: unknown): DeleteDocumentResponse {
  const record = asRecord(value);
  return {
    success: asBoolean(record.success),
    document_key: asString(record.document_key),
    deleted_chunk_count: asNonNegativeInteger(record.deleted_chunk_count),
    deleted_file_count: asNonNegativeInteger(record.deleted_file_count),
  };
}

export function parseConfig(value: unknown): PublicConfigResponse {
  const record = asRecord(value);
  const retrievalMode = asString(record.retrieval_mode);
  if (retrievalMode !== "similarity" && retrievalMode !== "mmr") invalid();
  if (!Array.isArray(record.supported_file_types)) invalid();
  return {
    retrieval_mode: retrievalMode,
    top_k: asPositiveInteger(record.top_k),
    chunk_size: asPositiveInteger(record.chunk_size),
    chunk_overlap: asNonNegativeInteger(record.chunk_overlap),
    context_budget: asPositiveInteger(record.context_budget),
    max_cosine_distance: asNullableNumber(record.max_cosine_distance),
    supported_file_types: record.supported_file_types.map(asString),
    max_upload_size: asPositiveInteger(record.max_upload_size),
  };
}

function parseComponent(value: unknown): ServiceComponentHealth {
  const record = asRecord(value);
  const component: ServiceComponentHealth = {
    status: asString(record.status),
  };
  if (record.model !== undefined) component.model = asString(record.model);
  if (record.dimension !== undefined) {
    component.dimension = asNullableNumber(record.dimension);
  }
  if (record.collection !== undefined) {
    component.collection = asString(record.collection);
  }
  if (record.document_count !== undefined) {
    component.document_count = asNonNegativeInteger(record.document_count);
  }
  if (record.chunk_count !== undefined) {
    component.chunk_count = asNonNegativeInteger(record.chunk_count);
  }
  return component;
}

function parseDocument(value: unknown): ApiDocument {
  const record = asRecord(value);
  return {
    document_key: asString(record.document_key),
    original_filename: asString(record.original_filename),
    file_type: asString(record.file_type),
    file_size: asNullableNumber(record.file_size),
    chunk_count: asNonNegativeInteger(record.chunk_count),
    created_at: asString(record.created_at),
    updated_at: asString(record.updated_at),
    status: asString(record.status),
  };
}

function asRecord(value: unknown): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    invalid();
  }
  return value as Record<string, unknown>;
}

function asString(value: unknown): string {
  if (typeof value !== "string") invalid();
  return value;
}

function asBoolean(value: unknown): boolean {
  if (typeof value !== "boolean") invalid();
  return value;
}

function asNumber(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value)) invalid();
  return value;
}

function asNullableNumber(value: unknown): number | null {
  return value === null ? null : asNumber(value);
}

function asNonNegativeInteger(value: unknown): number {
  const number = asNumber(value);
  if (!Number.isInteger(number) || number < 0) invalid();
  return number;
}

function asPositiveInteger(value: unknown): number {
  const number = asNumber(value);
  if (!Number.isInteger(number) || number <= 0) invalid();
  return number;
}

function invalid(): never {
  throw new ApiClientError({
    code: "INVALID_RESPONSE",
    message: "后端返回了无法识别的数据结构。",
  });
}
