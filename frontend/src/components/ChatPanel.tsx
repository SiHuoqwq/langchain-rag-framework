import type { AnswerSection, EvidenceSource } from "../types";
import { AssistantAnswer } from "./AssistantAnswer";
import { Composer } from "./Composer";
import { UserMessage } from "./UserMessage";

interface ChatPanelProps {
  question: string;
  answerLead: string;
  answerSections: AnswerSection[];
  selectedSourceId: EvidenceSource["id"];
  onSelectSource: (sourceId: EvidenceSource["id"]) => void;
}

export function ChatPanel({
  question,
  answerLead,
  answerSections,
  selectedSourceId,
  onSelectSource,
}: ChatPanelProps) {
  return (
    <main
      aria-label="问答工作区"
      className="panel-shell chat-panel min-h-0"
    >
      <div className="flex h-12 shrink-0 items-center border-b border-border px-5">
        <div>
          <h2 className="text-[13px] font-semibold text-text-primary">
            当前问答
          </h2>
          <p className="font-data text-[9px] uppercase tracking-[0.1em] text-text-muted">
            grounded answer · similarity
          </p>
        </div>
        <span className="ml-auto font-data text-[10px] text-text-muted">
          2 个有效来源
        </span>
      </div>

      <div className="chat-scroll min-h-0 flex-1 overflow-y-auto px-6 py-5">
        <UserMessage question={question} />
        <AssistantAnswer
          lead={answerLead}
          sections={answerSections}
          selectedSourceId={selectedSourceId}
          onSelectSource={onSelectSource}
        />
      </div>

      <Composer />
    </main>
  );
}
