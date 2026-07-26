import { useEffect, useMemo, useState } from "react";

import type { HealthResponse } from "./api/contracts";
import { emptyConversationState } from "./chat/reducer";
import { useConversation } from "./chat/useConversation";
import { AppShell } from "./components/AppShell";
import { ChatPanel } from "./components/ChatPanel";
import { EvidencePanel } from "./components/EvidencePanel";
import { KnowledgePanel } from "./components/KnowledgePanel";
import { useKnowledgeBase } from "./knowledge/useKnowledgeBase";
import type {
  KnowledgeStats,
  SystemStatus,
} from "./types";

export default function App() {
  const knowledge = useKnowledgeBase();
  const [selectedDocumentKey, setSelectedDocumentKey] = useState<
    string | null
  >(null);
  const config = knowledge.config.data;
  const conversation = useConversation(emptyConversationState(), {
    retrievalMode: config?.retrieval_mode,
    topK: config?.top_k,
  });
  const documents = knowledge.documents.items;
  const canAsk =
    knowledge.documents.status === "ready" && documents.length > 0;
  const knownDocumentKeys = useMemo(
    () =>
      knowledge.documents.status === "ready"
        ? new Set(documents.map(({ document_key }) => document_key))
        : null,
    [documents, knowledge.documents.status],
  );

  useEffect(() => {
    if (
      selectedDocumentKey &&
      documents.some(
        ({ document_key }) => document_key === selectedDocumentKey,
      )
    ) {
      return;
    }
    setSelectedDocumentKey(documents[0]?.document_key ?? null);
  }, [documents, selectedDocumentKey]);

  const status = systemStatus(
    knowledge.health.status,
    knowledge.health.data,
    documents.length,
  );
  const stats = knowledgeStats(documents, knowledge.health.data);

  return (
    <AppShell
      status={status}
      onRefreshHealth={() => void knowledge.refreshHealth()}
      knowledge={
        <KnowledgePanel
          documents={documents}
          stats={stats}
          loadStatus={knowledge.documents.status}
          loadError={knowledge.documents.error}
          uploadState={knowledge.uploadState}
          deleteState={knowledge.deleteState}
          selectedKey={selectedDocumentKey}
          onSelectDocument={setSelectedDocumentKey}
          onUpload={knowledge.upload}
          onDelete={knowledge.remove}
          onRefresh={() => void knowledge.refreshDocuments()}
        />
      }
      chat={
        <ChatPanel
          messages={conversation.state.messages}
          selectedAssistantId={conversation.state.selectedAssistantId}
          selectedSourceId={conversation.state.selectedSourceId}
          isGenerating={conversation.isGenerating}
          canAsk={canAsk}
          disabledReason={canAsk ? null : "请先上传文档"}
          knowledgeEmpty={
            knowledge.documents.status === "ready" &&
            documents.length === 0
          }
          onSend={
            canAsk
              ? conversation.send
              : async () => undefined
          }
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
          knownDocumentKeys={knownDocumentKeys}
          knowledgeEmpty={
            knowledge.documents.status === "ready" &&
            documents.length === 0
          }
          retrievalMode={config?.retrieval_mode}
          topK={config?.top_k}
          onSelectSource={conversation.selectSource}
        />
      }
    />
  );
}

function systemStatus(
  loadStatus: "loading" | "ready" | "error",
  health: HealthResponse | null,
  fallbackDocumentCount: number,
): SystemStatus {
  if (loadStatus === "loading" && !health) {
    return {
      state: "checking",
      label: "正在检查",
      knowledgeBase: "中文 RAG 工程知识库",
      documentCount: fallbackDocumentCount,
      chunkCount: 0,
      model: "等待服务状态",
      embeddingStatus: "checking",
      vectorStoreStatus: "checking",
      llmStatus: "checking",
    };
  }
  if (loadStatus === "error" && !health) {
    return {
      state: "offline",
      label: "后端离线",
      knowledgeBase: "中文 RAG 工程知识库",
      documentCount: fallbackDocumentCount,
      chunkCount: 0,
      model: "服务不可用",
      embeddingStatus: "unavailable",
      vectorStoreStatus: "unavailable",
      llmStatus: "unavailable",
    };
  }
  const degraded = health?.status !== "ok";
  return {
    state: degraded ? "degraded" : "online",
    label: degraded ? "服务降级" : "系统在线",
    knowledgeBase: "中文 RAG 工程知识库",
    documentCount:
      health?.vector_store.document_count ?? fallbackDocumentCount,
    chunkCount: health?.vector_store.chunk_count ?? 0,
    model: [
      health?.embedding.model,
      health?.vector_store.collection,
    ]
      .filter(Boolean)
      .join(" · "),
    embeddingStatus: health?.embedding.status ?? "unavailable",
    vectorStoreStatus:
      health?.vector_store.status ?? "unavailable",
    llmStatus: health?.llm.status ?? "unavailable",
  };
}

function knowledgeStats(
  documents: Array<{
    file_size: number | null;
    updated_at: string;
  }>,
  health: HealthResponse | null,
): KnowledgeStats {
  const bytes = documents.reduce(
    (total, document) => total + (document.file_size ?? 0),
    0,
  );
  const latest = documents
    .map(({ updated_at }) => Date.parse(updated_at))
    .filter(Number.isFinite)
    .sort((left, right) => right - left)[0];
  return {
    indexedSize: formatBytes(bytes),
    embeddingModel:
      health?.embedding.model?.replace("BAAI/", "") ?? "等待状态",
    lastIndexedAt: latest
      ? new Intl.DateTimeFormat("zh-CN", {
          month: "numeric",
          day: "numeric",
          hour: "2-digit",
          minute: "2-digit",
        }).format(latest)
      : "暂无索引",
  };
}

function formatBytes(value: number): string {
  if (value >= 1024 * 1024) {
    return `${(value / (1024 * 1024)).toFixed(1)} MB`;
  }
  if (value >= 1024) {
    return `${Math.ceil(value / 1024)} KB`;
  }
  return `${value} B`;
}
