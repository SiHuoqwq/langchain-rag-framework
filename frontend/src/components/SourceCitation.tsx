interface SourceCitationProps {
  assistantId: string;
  sourceId: string;
  selected: boolean;
  onSelect: (assistantId: string, sourceId: string) => void;
}

export function SourceCitation({
  assistantId,
  sourceId,
  selected,
  onSelect,
}: SourceCitationProps) {
  return (
    <button
      type="button"
      aria-label={`查看来源 ${sourceId}`}
      aria-pressed={selected}
      onClick={(event) => {
        event.stopPropagation();
        onSelect(assistantId, sourceId);
      }}
      className={`citation-chip ${
        selected ? "citation-chip--selected" : ""
      }`}
    >
      [{sourceId}]
    </button>
  );
}
