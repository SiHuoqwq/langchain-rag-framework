import type { EvidenceSource } from "../types";

interface SourceCitationProps {
  sourceId: EvidenceSource["id"];
  selected: boolean;
  onSelect: (sourceId: EvidenceSource["id"]) => void;
}

export function SourceCitation({
  sourceId,
  selected,
  onSelect,
}: SourceCitationProps) {
  return (
    <button
      type="button"
      aria-label={`查看来源 ${sourceId}`}
      aria-pressed={selected}
      onClick={() => onSelect(sourceId)}
      className={`citation-chip ${selected ? "citation-chip--selected" : ""}`}
    >
      [{sourceId}]
    </button>
  );
}
