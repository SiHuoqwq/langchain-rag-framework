import type { KnowledgeDocument } from "../types";
import { DocumentListItem } from "./DocumentListItem";

interface DocumentListProps {
  documents: KnowledgeDocument[];
  selectedId: string;
  onSelect: (id: string) => void;
}

export function DocumentList({
  documents,
  selectedId,
  onSelect,
}: DocumentListProps) {
  return (
    <div className="mt-2 space-y-1" aria-label="文档列表">
      {documents.map((document) => (
        <DocumentListItem
          key={document.id}
          document={document}
          selected={document.id === selectedId}
          onSelect={onSelect}
        />
      ))}
    </div>
  );
}
