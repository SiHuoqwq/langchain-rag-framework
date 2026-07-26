import {
  requestJson,
  type RequestJsonOptions,
} from "./client";
import type {
  DeleteDocumentResponse,
  DocumentListResponse,
  HealthResponse,
  PublicConfigResponse,
  UploadDocumentResponse,
} from "./contracts";
import {
  parseConfig,
  parseDelete,
  parseDocuments,
  parseHealth,
  parseUpload,
} from "./parsers";

type Fetcher = NonNullable<RequestJsonOptions["fetcher"]>;

export interface WorkbenchApi {
  getHealth(signal?: AbortSignal): Promise<HealthResponse>;
  getDocuments(signal?: AbortSignal): Promise<DocumentListResponse>;
  getConfig(signal?: AbortSignal): Promise<PublicConfigResponse>;
  uploadDocument(
    file: File,
    signal?: AbortSignal,
  ): Promise<UploadDocumentResponse>;
  deleteDocument(
    documentKey: string,
    signal?: AbortSignal,
  ): Promise<DeleteDocumentResponse>;
}

interface CreateWorkbenchApiOptions {
  fetcher?: Fetcher;
  baseUrl?: string;
}

export function createWorkbenchApi(
  options: CreateWorkbenchApiOptions = {},
): WorkbenchApi {
  const json = <T>(
    path: string,
    init?: RequestInit,
    acceptedStatuses?: number[],
  ) =>
    requestJson<T>(path, {
      fetcher: options.fetcher,
      baseUrl: options.baseUrl,
      init,
      acceptedStatuses,
    });

  return {
    getHealth: async (signal) =>
      parseHealth(await json<unknown>(
        "/api/health",
        { signal },
        [503],
      )),
    getDocuments: async (signal) =>
      parseDocuments(await json<unknown>("/api/documents", { signal })),
    getConfig: async (signal) =>
      parseConfig(await json<unknown>("/api/config", { signal })),
    uploadDocument: async (file, signal) => {
      const body = new FormData();
      body.append("file", file, file.name);
      return parseUpload(await json<unknown>(
        "/api/documents/upload",
        {
          method: "POST",
          body,
          signal,
        },
      ));
    },
    deleteDocument: async (documentKey, signal) =>
      parseDelete(await json<unknown>(
        `/api/documents/${encodeURIComponent(documentKey)}`,
        {
          method: "DELETE",
          signal,
        },
      )),
  };
}

export const workbenchApi = createWorkbenchApi();
