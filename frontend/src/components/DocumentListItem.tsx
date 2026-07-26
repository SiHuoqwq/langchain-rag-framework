import {
  FileCode2,
  FileText,
  LoaderCircle,
  Trash2,
} from "lucide-react";

import type { ApiDocument } from "../api/contracts";

interface DocumentListItemProps {
  document: ApiDocument;
  selected: boolean;
  deleting: boolean;
  onSelect: (documentKey: string) => void;
  onRequestDelete: (document: ApiDocument) => void;
}

export function DocumentListItem({
  document,
  selected,
  deleting,
  onSelect,
  onRequestDelete,
}: DocumentListItemProps) {
  const type = displayFileType(document.file_type);
  const Icon = type === "MD" ? FileCode2 : FileText;

  return (
    <div
      className={`document-row group w-full text-left ${
        selected ? "document-row--selected" : ""
      }`}
    >
      <button
        type="button"
        aria-label={`选择文档 ${document.original_filename}`}
        aria-pressed={selected}
        onClick={() => onSelect(document.document_key)}
        className="absolute inset-0 rounded-control focus-visible:outline-2 focus-visible:outline-primary"
      />
      <span
        aria-hidden="true"
        className={`relative grid size-8 shrink-0 place-items-center rounded-control ${
          selected
            ? "bg-primary-muted text-primary"
            : "bg-surface-muted text-text-secondary"
        }`}
      >
        <Icon aria-hidden="true" className="size-4" />
      </span>
      <span className="relative min-w-0 flex-1 pointer-events-none">
        <span className="block truncate text-[13px] font-medium leading-5 text-text-primary">
          {document.original_filename}
        </span>
        <span className="mt-0.5 flex items-center gap-1.5 font-data text-[10px] text-text-muted">
          <span>{type}</span>
          <span aria-hidden="true">·</span>
          <span>{document.chunk_count} Chunks</span>
          <span aria-hidden="true">·</span>
          <span>{formatUpdatedAt(document.updated_at)}</span>
        </span>
      </span>
      <button
        type="button"
        aria-label={`删除 ${document.original_filename}`}
        disabled={deleting}
        onClick={() => onRequestDelete(document)}
        className="relative grid size-7 shrink-0 place-items-center rounded-control text-text-muted opacity-0 transition group-hover:opacity-100 focus:opacity-100 focus-visible:outline-2 focus-visible:outline-danger disabled:cursor-wait disabled:opacity-100"
      >
        {deleting ? (
          <LoaderCircle
            aria-hidden="true"
            className="size-3.5 animate-spin"
          />
        ) : (
          <Trash2 aria-hidden="true" className="size-3.5" />
        )}
      </button>
    </div>
  );
}

function displayFileType(value: string): "PDF" | "MD" | "TXT" {
  const normalized = value.toLowerCase();
  if (normalized === "markdown" || normalized === "md") return "MD";
  if (normalized === "pdf") return "PDF";
  return "TXT";
}

function formatUpdatedAt(value: string): string {
  const timestamp = Date.parse(value);
  if (!Number.isFinite(timestamp)) return "时间未知";
  return new Intl.DateTimeFormat("zh-CN", {
    month: "numeric",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(timestamp);
}
