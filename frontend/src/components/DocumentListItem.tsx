import { FileCode2, FileText } from "lucide-react";

import type { KnowledgeDocument } from "../types";

interface DocumentListItemProps {
  document: KnowledgeDocument;
  selected: boolean;
  onSelect: (id: string) => void;
}

export function DocumentListItem({
  document,
  selected,
  onSelect,
}: DocumentListItemProps) {
  const Icon = document.type === "MD" ? FileCode2 : FileText;

  return (
    <button
      type="button"
      onClick={() => onSelect(document.id)}
      aria-pressed={selected}
      className={`document-row group w-full text-left ${
        selected ? "document-row--selected" : ""
      }`}
    >
      <span
        className={`grid size-8 shrink-0 place-items-center rounded-control ${
          selected
            ? "bg-primary-muted text-primary"
            : "bg-surface-muted text-text-secondary"
        }`}
      >
        <Icon aria-hidden="true" className="size-4" />
      </span>
      <span className="min-w-0 flex-1">
        <span className="block truncate text-[13px] font-medium leading-5 text-text-primary">
          {document.name}
        </span>
        <span className="mt-0.5 flex items-center gap-1.5 font-data text-[10px] text-text-muted">
          <span>{document.type}</span>
          <span aria-hidden="true">·</span>
          <span>{document.chunkCount} Chunks</span>
          <span aria-hidden="true">·</span>
          <span>{document.updatedAt}</span>
        </span>
      </span>
    </button>
  );
}
