import { useState } from "react";

import { emptyConversationState } from "./chat/reducer";
import { useConversation } from "./chat/useConversation";
import { AppShell } from "./components/AppShell";
import { ChatPanel } from "./components/ChatPanel";
import { EvidencePanel } from "./components/EvidencePanel";
import { KnowledgePanel } from "./components/KnowledgePanel";
import { documents, knowledgeStats, systemStatus } from "./data/mockData";

export default function App() {
  const [selectedDocumentId, setSelectedDocumentId] = useState(
    documents[0].id,
  );
  const conversation = useConversation(emptyConversationState());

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
          messages={conversation.state.messages}
          selectedAssistantId={conversation.state.selectedAssistantId}
          selectedSourceId={conversation.state.selectedSourceId}
          isGenerating={conversation.isGenerating}
          onSend={conversation.send}
          onStop={conversation.stop}
          onClear={conversation.clear}
          onNewConversation={conversation.startNewConversation}
          onSelectAssistant={conversation.selectAssistant}
          onSelectSource={conversation.selectSource}
        />
      }
      evidence={
        <EvidencePanel
          assistant={conversation.selectedAssistant}
          selectedSourceId={conversation.state.selectedSourceId}
          onSelectSource={conversation.selectSource}
        />
      }
    />
  );
}
