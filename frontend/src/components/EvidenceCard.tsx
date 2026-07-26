import { CheckCircle2, FileText, LocateFixed } from "lucide-react";

import type { EvidenceSource } from "../types";
import { StatusBadge } from "./StatusBadge";

interface EvidenceCardProps {
  source: EvidenceSource;
  selected: boolean;
  onSelect: (sourceId: EvidenceSource["id"]) => void;
}

export function EvidenceCard({
  source,
  selected,
  onSelect,
}: EvidenceCardProps) {
  return (
    <article
      aria-label={`来源 ${source.id}`}
      aria-current={selected ? "true" : undefined}
      className={`evidence-card ${selected ? "evidence-card--selected" : ""}`}
    >
      <button
        type="button"
        onClick={() => onSelect(source.id)}
        className="w-full text-left focus-visible:outline-none"
        aria-label={`选择来源 ${source.id}`}
      >
        <div className="flex items-center gap-2">
          <span className="source-index">{source.id}</span>
          <StatusBadge label={source.relevance} tone="evidence" />
          {source.usedInPrompt ? (
            <span className="ml-auto inline-flex items-center gap-1 text-[11px] font-medium text-success">
              <CheckCircle2 aria-hidden="true" className="size-3" />
              已用于回答
            </span>
          ) : (
            <span className="ml-auto text-[11px] text-text-muted">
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
            <p className="mt-0.5 flex items-center gap-1.5 font-data text-[10px] text-text-muted">
              <span>{source.location}</span>
              <span aria-hidden="true">·</span>
              <span>{source.chunkLabel}</span>
            </p>
          </div>
        </div>

        <blockquote className="mt-3 text-[12px] leading-5 text-text-secondary">
          “{source.excerpt}”
        </blockquote>

        <div className="mt-3 flex items-center gap-1 font-data text-[10px] font-semibold uppercase tracking-[0.08em] text-evidence">
          <LocateFixed aria-hidden="true" className="size-3" />
          定位原文
        </div>
      </button>
    </article>
  );
}
