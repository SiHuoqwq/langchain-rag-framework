import { Database, Search, Upload } from "lucide-react";

import type { KnowledgeDocument, KnowledgeStats } from "../types";
import { DocumentList } from "./DocumentList";

interface KnowledgePanelProps {
  documents: KnowledgeDocument[];
  stats: KnowledgeStats;
  selectedId: string;
  onSelectDocument: (id: string) => void;
}

export function KnowledgePanel({
  documents,
  stats,
  selectedId,
  onSelectDocument,
}: KnowledgePanelProps) {
  return (
    <aside
      aria-label="知识库"
      className="panel-shell knowledge-panel min-h-0"
    >
      <div className="flex items-start justify-between gap-3 px-4 pb-3 pt-4">
        <div>
          <p className="section-eyebrow">Knowledge base</p>
          <h2 className="mt-1 text-[15px] font-semibold text-text-primary">
            知识库
          </h2>
        </div>
        <button
          type="button"
          className="inline-flex h-8 items-center gap-1.5 rounded-control bg-primary px-2.5 text-[11px] font-medium text-white transition-colors hover:bg-primary-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
        >
          <Upload aria-hidden="true" className="size-3.5" />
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
            placeholder="搜索文档"
            className="h-9 w-full rounded-control border border-border bg-surface-muted pl-9 pr-3 text-[12px] text-text-primary outline-none transition focus:border-primary focus:bg-surface focus:ring-2 focus:ring-primary-muted"
          />
        </label>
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
        <DocumentList
          documents={documents}
          selectedId={selectedId}
          onSelect={onSelectDocument}
        />
      </div>

      <div className="border-t border-border px-4 py-3.5">
        <div className="flex items-center gap-2 text-[11px] text-text-secondary">
          <Database aria-hidden="true" className="size-3.5 text-evidence" />
          <span>索引容量</span>
          <strong className="ml-auto font-data font-semibold text-text-primary">
            {stats.indexedSize}
          </strong>
        </div>
        <div className="mt-2 h-1 overflow-hidden rounded-full bg-surface-muted">
          <div className="h-full w-[42%] rounded-full bg-evidence" />
        </div>
        <div className="mt-2 flex justify-between font-data text-[10px] text-text-muted">
          <span>{stats.embeddingModel}</span>
          <span>{stats.lastIndexedAt}</span>
        </div>
      </div>
    </aside>
  );
}
