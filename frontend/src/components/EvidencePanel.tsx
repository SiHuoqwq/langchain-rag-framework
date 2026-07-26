import {
  CircleStop,
  Link2,
  LoaderCircle,
  ShieldAlert,
  TriangleAlert,
} from "lucide-react";

import type { AssistantChatMessage } from "../chat/types";
import { EvidenceCard } from "./EvidenceCard";

interface EvidencePanelProps {
  assistant: AssistantChatMessage | null;
  selectedSourceId: string | null;
  knownDocumentKeys: Set<string> | null;
  knowledgeEmpty: boolean;
  retrievalMode?: "similarity" | "mmr";
  topK?: number;
  onSelectSource: (assistantId: string, sourceId: string) => void;
}

export function EvidencePanel({
  assistant,
  selectedSourceId,
  knownDocumentKeys,
  knowledgeEmpty,
  retrievalMode,
  topK,
  onSelectSource,
}: EvidencePanelProps) {
  const sources = assistant?.sources ?? [];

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
          当前展示所选回答自己的证据快照。切换旧回答时，来源也会同步切换。
        </p>
      </div>

      <div className="evidence-scroll min-h-0 flex-1 overflow-y-auto px-3 py-3">
        {assistant?.status === "streaming" && sources.length === 0 ? (
          <EvidenceState
            Icon={LoaderCircle}
            title="正在准备来源"
            body="检索完成后，本轮使用的证据会在这里逐条出现。"
            spinning
          />
        ) : assistant?.status === "refused" ? (
          <EvidenceState
            Icon={ShieldAlert}
            title="本轮没有有效来源"
            body="检索结果未达到回答条件，因此系统选择拒答。"
          />
        ) : assistant?.status === "error" ? (
          <EvidenceState
            Icon={TriangleAlert}
            title="来源加载失败"
            body="本轮请求发生错误，旧回答的来源快照仍然保留。"
          />
        ) : assistant?.status === "stopped" && sources.length === 0 ? (
          <EvidenceState
            Icon={CircleStop}
            title="生成已停止"
            body="停止前尚未收到可展示的来源信息。"
          />
        ) : sources.length ? (
          <div className="evidence-spine">
            {sources.map((source) => (
              <EvidenceCard
                key={source.id}
                source={source}
                selected={source.id === selectedSourceId}
                documentDeleted={
                  knownDocumentKeys !== null &&
                  source.documentKey !== null &&
                  !knownDocumentKeys.has(source.documentKey)
                }
                onSelect={(sourceId) =>
                  assistant &&
                  onSelectSource(assistant.id, sourceId)
                }
              />
            ))}
          </div>
        ) : knowledgeEmpty ? (
          <EvidenceState
            Icon={Link2}
            title="知识库暂无来源"
            body="上传并索引文档后，本轮检索证据会显示在这里。"
          />
        ) : (
          <EvidenceState
            Icon={Link2}
            title="选择一条回答"
            body="点击任意 AI 回答或其中的来源标记，查看对应证据。"
          />
        )}
      </div>

      <div className="shrink-0 border-t border-border px-4 py-3">
        <div className="flex items-center justify-between text-[11px] text-text-muted">
          <span>检索模式</span>
          <span className="font-data font-semibold text-text-secondary">
            {retrievalMode ?? "server default"} · top_k{" "}
            {topK ?? "default"}
          </span>
        </div>
      </div>
    </aside>
  );
}

function EvidenceState({
  Icon,
  title,
  body,
  spinning = false,
}: {
  Icon: typeof Link2;
  title: string;
  body: string;
  spinning?: boolean;
}) {
  return (
    <div className="evidence-empty" role="status">
      <div className="evidence-empty-icon">
        <Icon
          aria-hidden="true"
          className={`size-5 ${spinning ? "animate-spin" : ""}`}
        />
      </div>
      <h3>{title}</h3>
      <p>{body}</p>
    </div>
  );
}
