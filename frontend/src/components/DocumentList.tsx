import type { ApiDocument } from "../api/contracts";
import { DocumentListItem } from "./DocumentListItem";

interface DocumentListProps {
  documents: ApiDocument[];
  selectedKey: string | null;
  deletingKey: string | null;
  onSelect: (documentKey: string) => void;
  onRequestDelete: (document: ApiDocument) => void;
}

export function DocumentList({
  documents,
  selectedKey,
  deletingKey,
  onSelect,
  onRequestDelete,
}: DocumentListProps) {
  return (
    <div className="mt-2 space-y-1" aria-label="文档列表">
      {documents.map((document) => (
        <DocumentListItem
          key={document.document_key}
          document={document}
          selected={document.document_key === selectedKey}
          deleting={document.document_key === deletingKey}
          onSelect={onSelect}
          onRequestDelete={onRequestDelete}
        />
      ))}
    </div>
  );
}
