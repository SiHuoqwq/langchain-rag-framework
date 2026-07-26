import { BookOpenText, Database, FileText, Settings } from "lucide-react";

import type { SystemStatus } from "../types";
import { StatusBadge } from "./StatusBadge";

interface TopBarProps {
  status: SystemStatus;
}

export function TopBar({ status }: TopBarProps) {
  return (
    <header
      className="flex h-[68px] shrink-0 items-center justify-between border-b border-border bg-surface px-5"
      role="banner"
    >
      <div className="flex min-w-0 items-center gap-3">
        <div className="grid size-9 shrink-0 place-items-center rounded-control bg-primary text-white shadow-brand">
          <BookOpenText aria-hidden="true" className="size-[18px]" />
        </div>
        <div className="min-w-0">
          <div className="flex items-baseline gap-2.5">
            <h1 className="truncate text-[16px] font-semibold tracking-[-0.01em] text-text-primary">
              智能文档问答
            </h1>
            <span className="hidden font-data text-[10px] font-semibold uppercase tracking-[0.14em] text-text-muted sm:inline">
              RAG Workbench
            </span>
          </div>
          <p className="mt-0.5 truncate text-[11px] text-text-secondary">
            {status.knowledgeBase}
          </p>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <StatusBadge label={status.label} tone="success" />
        <div className="hidden h-8 items-center gap-4 border-l border-border pl-4 lg:flex">
          <span className="inline-flex items-center gap-1.5 text-[12px] text-text-secondary">
            <FileText aria-hidden="true" className="size-3.5" />
            <strong className="font-data font-semibold text-text-primary">
              {status.documentCount}
            </strong>
            份文档
          </span>
          <span className="inline-flex items-center gap-1.5 text-[12px] text-text-secondary">
            <Database aria-hidden="true" className="size-3.5" />
            <strong className="font-data font-semibold text-text-primary">
              {status.chunkCount}
            </strong>
            Chunks
          </span>
        </div>
        <button
          type="button"
          aria-label="设置（静态原型）"
          className="ml-1 grid size-9 place-items-center rounded-control text-text-secondary transition-colors hover:bg-surface-muted hover:text-text-primary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
        >
          <Settings aria-hidden="true" className="size-[17px]" />
        </button>
      </div>
    </header>
  );
}
