import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import { ApiClientError } from "../api/client";
import type {
  ApiDocument,
  HealthResponse,
  PublicConfigResponse,
} from "../api/contracts";
import {
  workbenchApi,
  type WorkbenchApi,
} from "../api/workbench";
import { validateUploadFile } from "../api/validation";

export type LoadStatus = "loading" | "ready" | "error";
export type OperationPhase =
  | "idle"
  | "uploading"
  | "processing"
  | "deleting"
  | "success"
  | "error";

export interface LoadState<T> {
  status: LoadStatus;
  data: T | null;
  error: string | null;
}

export interface DocumentLoadState {
  status: LoadStatus;
  items: ApiDocument[];
  error: string | null;
}

export interface OperationState {
  phase: OperationPhase;
  fileName?: string;
  documentKey?: string;
  message: string | null;
}

const DEFAULT_MAX_UPLOAD_SIZE = 20 * 1024 * 1024;
const DEFAULT_SUPPORTED_FILE_TYPES = ["pdf", "txt", "markdown"];

export function useKnowledgeBase(api: WorkbenchApi = workbenchApi) {
  const [health, setHealth] = useState<LoadState<HealthResponse>>({
    status: "loading",
    data: null,
    error: null,
  });
  const [documents, setDocuments] = useState<DocumentLoadState>({
    status: "loading",
    items: [],
    error: null,
  });
  const [config, setConfig] = useState<
    LoadState<PublicConfigResponse>
  >({
    status: "loading",
    data: null,
    error: null,
  });
  const [uploadState, setUploadState] = useState<OperationState>({
    phase: "idle",
    message: null,
  });
  const [deleteState, setDeleteState] = useState<OperationState>({
    phase: "idle",
    message: null,
  });
  const healthRequestId = useRef(0);
  const documentRequestId = useRef(0);
  const configRequestId = useRef(0);

  const refreshHealth = useCallback(
    async (signal?: AbortSignal) => {
      const requestId = ++healthRequestId.current;
      setHealth((current) => ({
        ...current,
        status: "loading",
        error: null,
      }));
      try {
        const data = await api.getHealth(signal);
        if (requestId !== healthRequestId.current) return true;
        setHealth({ status: "ready", data, error: null });
        return true;
      } catch (error) {
        if (requestId !== healthRequestId.current) return true;
        if (isAbortError(error)) return false;
        setHealth((current) => ({
          status: "error",
          data: current.data,
          error: safeMessage(
            error,
            "无法连接后端服务，请检查服务是否已启动。",
          ),
        }));
        return false;
      }
    },
    [api],
  );

  const refreshDocuments = useCallback(
    async (signal?: AbortSignal) => {
      const requestId = ++documentRequestId.current;
      setDocuments((current) => ({
        ...current,
        status: "loading",
        error: null,
      }));
      try {
        const response = await api.getDocuments(signal);
        if (requestId !== documentRequestId.current) return true;
        setDocuments({
          status: "ready",
          items: response.documents,
          error: null,
        });
        return true;
      } catch (error) {
        if (requestId !== documentRequestId.current) return true;
        if (isAbortError(error)) return false;
        setDocuments((current) => ({
          status: "error",
          items: current.items,
          error: safeMessage(
            error,
            "文档列表加载失败，请稍后重试。",
          ),
        }));
        return false;
      }
    },
    [api],
  );

  const refreshConfig = useCallback(
    async (signal?: AbortSignal) => {
      const requestId = ++configRequestId.current;
      setConfig((current) => ({
        ...current,
        status: "loading",
        error: null,
      }));
      try {
        const data = await api.getConfig(signal);
        if (requestId !== configRequestId.current) return true;
        setConfig({ status: "ready", data, error: null });
        return true;
      } catch (error) {
        if (requestId !== configRequestId.current) return true;
        if (isAbortError(error)) return false;
        setConfig((current) => ({
          status: "error",
          data: current.data,
          error: safeMessage(
            error,
            "公开配置暂时无法读取，将使用安全上传限制。",
          ),
        }));
        return false;
      }
    },
    [api],
  );

  const refreshAll = useCallback(
    async (signal?: AbortSignal) => {
      await Promise.all([
        refreshHealth(signal),
        refreshDocuments(signal),
        refreshConfig(signal),
      ]);
    },
    [refreshConfig, refreshDocuments, refreshHealth],
  );

  useEffect(() => {
    const controller = new AbortController();
    void refreshAll(controller.signal);
    return () => controller.abort();
  }, [refreshAll]);

  const upload = useCallback(
    async (file: File) => {
      const limits = {
        supportedFileTypes:
          config.data?.supported_file_types ??
          DEFAULT_SUPPORTED_FILE_TYPES,
        maxUploadSize:
          config.data?.max_upload_size ?? DEFAULT_MAX_UPLOAD_SIZE,
      };
      try {
        validateUploadFile(file, limits);
        setUploadState({
          phase: "uploading",
          fileName: file.name,
          message: "正在上传文档。",
        });
        const request = api.uploadDocument(file);
        setUploadState({
          phase: "processing",
          fileName: file.name,
          message: "正在解析并建立索引。",
        });
        const response = await request;
        setDocuments((current) => ({
          ...current,
          items: upsertDocument(current.items, response.document),
        }));
        const [documentsRefreshed, healthRefreshed] =
          await Promise.all([refreshDocuments(), refreshHealth()]);
        if (!documentsRefreshed || !healthRefreshed) {
          setUploadState({
            phase: "error",
            fileName: file.name,
            message: "文档已上传，但状态刷新失败，请重新加载。",
          });
          return;
        }
        setUploadState({
          phase: "success",
          fileName: file.name,
          message: "文档已加入知识库。",
        });
      } catch (error) {
        if (isAbortError(error)) return;
        setUploadState({
          phase: "error",
          fileName: file.name,
          message: safeMessage(
            error,
            "文档上传失败，请稍后重试。",
          ),
        });
      }
    },
    [api, config.data, refreshDocuments, refreshHealth],
  );

  const remove = useCallback(
    async (documentKey: string) => {
      setDeleteState({
        phase: "deleting",
        documentKey,
        message: "正在删除文档及其向量数据。",
      });
      try {
        await api.deleteDocument(documentKey);
        setDocuments((current) => ({
          ...current,
          items: current.items.filter(
            (document) => document.document_key !== documentKey,
          ),
        }));
        const [documentsRefreshed, healthRefreshed] =
          await Promise.all([refreshDocuments(), refreshHealth()]);
        if (!documentsRefreshed || !healthRefreshed) {
          setDeleteState({
            phase: "error",
            documentKey,
            message: "文档已删除，但状态刷新失败，请重新加载。",
          });
          return;
        }
        setDeleteState({
          phase: "success",
          documentKey,
          message: "文档已从当前知识库删除。",
        });
      } catch (error) {
        if (isAbortError(error)) return;
        setDeleteState({
          phase: "error",
          documentKey,
          message: safeMessage(
            error,
            "文档删除失败，请稍后重试。",
          ),
        });
      }
    },
    [api, refreshDocuments, refreshHealth],
  );

  return {
    health,
    documents,
    config,
    uploadState,
    deleteState,
    refreshHealth,
    refreshDocuments,
    refreshConfig,
    refreshAll,
    upload,
    remove,
  };
}

function safeMessage(error: unknown, fallback: string): string {
  return error instanceof ApiClientError ? error.message : fallback;
}

function isAbortError(error: unknown): boolean {
  return (
    error instanceof DOMException &&
    error.name === "AbortError"
  );
}

function upsertDocument(
  documents: ApiDocument[],
  updated: ApiDocument,
): ApiDocument[] {
  return [
    updated,
    ...documents.filter(
      (document) => document.document_key !== updated.document_key,
    ),
  ];
}
