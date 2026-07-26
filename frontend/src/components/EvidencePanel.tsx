import { Link2 } from "lucide-react";

import type { EvidenceSource } from "../types";
import { EvidenceCard } from "./EvidenceCard";

interface EvidencePanelProps {
  sources: EvidenceSource[];
  selectedSourceId: EvidenceSource["id"];
  onSelectSource: (sourceId: EvidenceSource["id"]) => void;
}

export function EvidencePanel({
  sources,
  selectedSourceId,
  onSelectSource,
}: EvidencePanelProps) {
  return (
    <aside
      aria-label="来源证据"
      className="panel-shell evidence-panel-shell min-h-0"
    >
      <div className="shrink-0 border-b border-border px-4 pb-3 pt-4">
        <div className="flex items-start gap-2.5">
          <div className="grid size-8 place-items-center rounded-control bg-evidence-muted text-evidence">
            <Link2 aria-hidden="true" className="size-4" />
          </div>
          <div>
            <p className="section-eyebrow text-evidence">Evidence trace</p>
            <h2 className="mt-1 text-[15px] font-semibold text-text-primary">
              来源证据
            </h2>
          </div>
          <span className="ml-auto font-data text-[10px] text-text-muted">
            {sources.length} 条
          </span>
        </div>
        <p className="mt-3 text-[12px] leading-5 text-text-secondary">
          回答中的引用编号与证据卡片一一对应。选择引用可快速核对原文。
        </p>
      </div>

      <div className="evidence-scroll min-h-0 flex-1 overflow-y-auto px-3 py-3">
        <div className="evidence-spine">
          {sources.map((source) => (
            <EvidenceCard
              key={source.id}
              source={source}
              selected={source.id === selectedSourceId}
              onSelect={onSelectSource}
            />
          ))}
        </div>
      </div>

      <div className="shrink-0 border-t border-border px-4 py-3">
        <div className="flex items-center justify-between text-[11px] text-text-muted">
          <span>检索模式</span>
          <span className="font-data font-semibold text-text-secondary">
            similarity · top_k 4
          </span>
        </div>
      </div>
    </aside>
  );
}
