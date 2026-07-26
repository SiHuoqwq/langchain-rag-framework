import { CheckCircle2, FileText, LocateFixed } from "lucide-react";

import type { EvidenceSource } from "../chat/types";
import { StatusBadge } from "./StatusBadge";

interface EvidenceCardProps {
  source: EvidenceSource;
  selected: boolean;
  documentDeleted: boolean;
  onSelect: (sourceId: string) => void;
}

export function EvidenceCard({
  source,
  selected,
  documentDeleted,
  onSelect,
}: EvidenceCardProps) {
  const location =
    source.page === null ? "文档片段" : `第 ${source.page} 页`;
  const chunkLabel = [
    source.chunkIndex === null ? null : `Chunk ${source.chunkIndex}`,
    source.startIndex === null ? null : `起始 ${source.startIndex}`,
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <article
      aria-label={`来源 ${source.id}`}
      aria-current={selected ? "true" : undefined}
      className={`evidence-card ${
        selected ? "evidence-card--selected" : ""
      }`}
    >
      <button
        type="button"
        onClick={() => onSelect(source.id)}
        className="w-full text-left focus-visible:outline-none"
        aria-label={`选择来源 ${source.id}`}
      >
        <div className="flex items-center gap-2">
          <span className="source-index">{source.id}</span>
          <StatusBadge
            label={
              source.distance === null
                ? "已检索"
                : `距离 ${source.distance.toFixed(3)}`
            }
            tone="evidence"
          />
          {source.usedInPrompt ? (
            <span className="ml-auto inline-flex items-center gap-1 text-[10px] font-medium text-success">
              <CheckCircle2 aria-hidden="true" className="size-3" />
              已用于回答
            </span>
          ) : (
            <span className="ml-auto text-[10px] text-text-muted">
              未进入 Prompt
            </span>
          )}
        </div>

        <div className="mt-3 flex items-start gap-2">
          <FileText
            aria-hidden="true"
            className="mt-0.5 size-3.5 shrink-0 text-text-muted"
          />
          <div className="min-w-0">
            <h3 className="truncate text-[13px] font-semibold text-text-primary">
              {source.fileName}
            </h3>
            <p className="mt-0.5 flex flex-wrap items-center gap-1.5 font-data text-[10px] text-text-muted">
              <span>{location}</span>
              {chunkLabel ? <span aria-hidden="true">·</span> : null}
              {chunkLabel ? <span>{chunkLabel}</span> : null}
            </p>
          </div>
        </div>

        <blockquote className="mt-3 line-clamp-6 text-[12px] leading-5 text-text-secondary">
          “{source.excerpt}”
        </blockquote>

        {documentDeleted ? (
          <div className="mt-3 rounded-control border border-warning/25 bg-warning-muted px-2.5 py-2 text-[10px] font-medium text-warning">
            来源文档已从当前知识库删除
          </div>
        ) : null}

        <div className="mt-3 flex items-center gap-1 font-data text-[10px] font-semibold uppercase tracking-[0.08em] text-evidence">
          <LocateFixed aria-hidden="true" className="size-3" />
          核对原文片段
        </div>
      </button>
    </article>
  );
}
