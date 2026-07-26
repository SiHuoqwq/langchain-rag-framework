import { useState } from "react";

import {
  answerLead,
  answerSections,
  documents,
  evidenceSources,
  knowledgeStats,
  systemStatus,
  userQuestion,
} from "./data/mockData";
import { AppShell } from "./components/AppShell";
import { ChatPanel } from "./components/ChatPanel";
import { EvidencePanel } from "./components/EvidencePanel";
import { KnowledgePanel } from "./components/KnowledgePanel";
import type { EvidenceSource } from "./types";

export default function App() {
  const [selectedDocumentId, setSelectedDocumentId] = useState(
    documents[0].id,
  );
  const [selectedSourceId, setSelectedSourceId] =
    useState<EvidenceSource["id"]>("S1");

  return (
    <AppShell
      status={systemStatus}
      knowledge={
        <KnowledgePanel
          documents={documents}
          stats={knowledgeStats}
          selectedId={selectedDocumentId}
          onSelectDocument={setSelectedDocumentId}
        />
      }
      chat={
        <ChatPanel
          question={userQuestion}
          answerLead={answerLead}
          answerSections={answerSections}
          selectedSourceId={selectedSourceId}
          onSelectSource={setSelectedSourceId}
        />
      }
      evidence={
        <EvidencePanel
          sources={evidenceSources}
          selectedSourceId={selectedSourceId}
          onSelectSource={setSelectedSourceId}
        />
      }
    />
  );
}
