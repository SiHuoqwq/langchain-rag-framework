import {
  AlertCircle,
  CheckCircle2,
  Database,
  FileUp,
  LoaderCircle,
  RefreshCw,
  Search,
  Upload,
} from "lucide-react";
import {
  useMemo,
  useRef,
  useState,
} from "react";

import type { ApiDocument } from "../api/contracts";
import type {
  LoadStatus,
  OperationState,
} from "../knowledge/useKnowledgeBase";
import type { KnowledgeStats } from "../types";
import { DeleteDocumentDialog } from "./DeleteDocumentDialog";
import { DocumentList } from "./DocumentList";

interface KnowledgePanelProps {
  documents: ApiDocument[];
  stats: KnowledgeStats;
  loadStatus: LoadStatus;
  loadError: string | null;
  uploadState: OperationState;
  deleteState: OperationState;
  selectedKey: string | null;
  onSelectDocument: (documentKey: string) => void;
  onUpload: (file: File) => Promise<void>;
  onDelete: (documentKey: string) => Promise<void>;
  onRefresh: () => void;
}

export function KnowledgePanel({
  documents,
  stats,
  loadStatus,
  loadError,
  uploadState,
  deleteState,
  selectedKey,
  onSelectDocument,
  onUpload,
  onDelete,
  onRefresh,
}: KnowledgePanelProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState("");
  const [dragging, setDragging] = useState(false);
  const [pendingDelete, setPendingDelete] =
    useState<ApiDocument | null>(null);
  const filteredDocuments = useMemo(() => {
    const normalized = query.trim().toLocaleLowerCase();
    return normalized
      ? documents.filter((document) =>
          document.original_filename
            .toLocaleLowerCase()
            .includes(normalized),
        )
      : documents;
  }, [documents, query]);
  const busyUploading =
    uploadState.phase === "uploading" ||
    uploadState.phase === "processing";
  const deleting =
    deleteState.phase === "deleting" &&
    deleteState.documentKey === pendingDelete?.document_key;

  function submitFiles(files: FileList | null) {
    const file = files?.item(0);
    if (file && !busyUploading) {
      void onUpload(file);
    }
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  return (
    <aside
      aria-label="知识库"
      className="panel-shell knowledge-panel min-h-0"
    >
      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,.txt,.md,.markdown"
        aria-label="选择文档上传"
        className="sr-only"
        disabled={busyUploading}
        onChange={(event) => submitFiles(event.target.files)}
      />

      <div className="flex items-start justify-between gap-3 px-4 pb-3 pt-4">
        <div>
          <p className="section-eyebrow">Knowledge base</p>
          <h2 className="mt-1 text-[15px] font-semibold text-text-primary">
            知识库
          </h2>
        </div>
        <button
          type="button"
          disabled={busyUploading}
          onClick={() => fileInputRef.current?.click()}
          className="inline-flex h-8 items-center gap-1.5 rounded-control bg-primary px-2.5 text-[11px] font-medium text-white transition-colors hover:bg-primary-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary disabled:cursor-wait disabled:opacity-60"
        >
          {busyUploading ? (
            <LoaderCircle
              aria-hidden="true"
              className="size-3.5 animate-spin"
            />
          ) : (
            <Upload aria-hidden="true" className="size-3.5" />
          )}
          上传
        </button>
      </div>

      <div className="px-3">
        <label className="relative block">
          <span className="sr-only">搜索文档</span>
          <Search
            aria-hidden="true"
            className="pointer-events-none absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-text-muted"
          />
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="搜索文档"
            className="h-9 w-full rounded-control border border-border bg-surface-muted pl-9 pr-3 text-[12px] text-text-primary outline-none transition focus:border-primary focus:bg-surface focus:ring-2 focus:ring-primary-muted"
          />
        </label>
        <button
          type="button"
          disabled={busyUploading}
          onClick={() => fileInputRef.current?.click()}
          onDragEnter={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragOver={(event) => event.preventDefault()}
          onDragLeave={(event) => {
            if (!event.currentTarget.contains(event.relatedTarget as Node)) {
              setDragging(false);
            }
          }}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            submitFiles(event.dataTransfer.files);
          }}
          className={`upload-dropzone ${dragging ? "upload-dropzone--active" : ""}`}
        >
          <FileUp aria-hidden="true" className="size-4" />
          <span>
            拖入文档或点击选择
            <small>PDF · TXT · MD</small>
          </span>
        </button>
        <OperationFeedback state={uploadState} />
        <OperationFeedback state={deleteState} />
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-3 pt-3">
        <div className="flex items-center justify-between px-2">
          <span className="text-[11px] font-medium text-text-secondary">
            全部文档
          </span>
          <span className="font-data text-[10px] text-text-muted">
            {documents.length} items
          </span>
        </div>

        {loadStatus === "loading" && documents.length === 0 ? (
          <PanelState
            icon={LoaderCircle}
            title="正在读取知识库"
            body="正在获取文档和索引状态。"
            spinning
          />
        ) : loadStatus === "error" && documents.length === 0 ? (
          <PanelState
            icon={AlertCircle}
            title="文档列表加载失败"
            body={loadError ?? "文档列表加载失败，请稍后重试。"}
            actionLabel="重新加载文档"
            onAction={onRefresh}
          />
        ) : filteredDocuments.length === 0 ? (
          <PanelState
            icon={FileUp}
            title={documents.length ? "没有匹配文档" : "知识库还是空的"}
            body={
              documents.length
                ? "尝试更换搜索关键词。"
                : "上传 PDF、TXT 或 Markdown，建立第一份可检索资料。"
            }
          />
        ) : (
          <DocumentList
            documents={filteredDocuments}
            selectedKey={selectedKey}
            deletingKey={
              deleteState.phase === "deleting"
                ? deleteState.documentKey ?? null
                : null
            }
            onSelect={onSelectDocument}
            onRequestDelete={setPendingDelete}
          />
        )}
      </div>

      <div className="border-t border-border px-4 py-3.5">
        <div className="flex items-center gap-2 text-[11px] text-text-secondary">
          <Database aria-hidden="true" className="size-3.5 text-evidence" />
          <span>已索引文件</span>
          <strong className="ml-auto font-data font-semibold text-text-primary">
            {stats.indexedSize}
          </strong>
        </div>
        <div className="mt-2 h-1 overflow-hidden rounded-full bg-surface-muted">
          <div
            className="h-full rounded-full bg-evidence transition-[width]"
            style={{ width: documents.length ? "42%" : "0%" }}
          />
        </div>
        <div className="mt-2 flex justify-between font-data text-[10px] text-text-muted">
          <span className="max-w-[150px] truncate">
            {stats.embeddingModel}
          </span>
          <span>{stats.lastIndexedAt}</span>
        </div>
      </div>

      {pendingDelete ? (
        <DeleteDocumentDialog
          fileName={pendingDelete.original_filename}
          deleting={deleting}
          onCancel={() => {
            if (!deleting) setPendingDelete(null);
          }}
          onConfirm={() => {
            void onDelete(pendingDelete.document_key).finally(() =>
              setPendingDelete(null),
            );
          }}
        />
      ) : null}
    </aside>
  );
}

function OperationFeedback({ state }: { state: OperationState }) {
  if (state.phase === "idle") return null;
  const Icon =
    state.phase === "success"
      ? CheckCircle2
      : state.phase === "error"
        ? AlertCircle
        : LoaderCircle;
  return (
    <div
      role={state.phase === "error" ? "alert" : "status"}
      className={`operation-feedback operation-feedback--${state.phase}`}
    >
      <Icon
        aria-hidden="true"
        className={`size-3.5 shrink-0 ${
          state.phase === "uploading" ||
          state.phase === "processing" ||
          state.phase === "deleting"
            ? "animate-spin"
            : ""
        }`}
      />
      <span>{state.message}</span>
    </div>
  );
}

function PanelState({
  icon: Icon,
  title,
  body,
  spinning = false,
  actionLabel,
  onAction,
}: {
  icon: typeof RefreshCw;
  title: string;
  body: string;
  spinning?: boolean;
  actionLabel?: string;
  onAction?: () => void;
}) {
  return (
    <div className="knowledge-state">
      <Icon
        aria-hidden="true"
        className={`size-5 ${spinning ? "animate-spin" : ""}`}
      />
      <strong>{title}</strong>
      <p>{body}</p>
      {actionLabel && onAction ? (
        <button type="button" onClick={onAction}>
          <RefreshCw aria-hidden="true" className="size-3" />
          {actionLabel}
        </button>
      ) : null}
    </div>
  );
}
