import {
  FileUp,
  MessageSquarePlus,
  Trash2,
} from "lucide-react";
import { useEffect, useRef } from "react";

import type { ChatMessage } from "../chat/types";
import { AssistantAnswer } from "./AssistantAnswer";
import { Composer } from "./Composer";
import { UserMessage } from "./UserMessage";

interface ChatPanelProps {
  messages: ChatMessage[];
  selectedAssistantId: string | null;
  selectedSourceId: string | null;
  isGenerating: boolean;
  canAsk: boolean;
  disabledReason: string | null;
  knowledgeEmpty: boolean;
  onSend: (question: string) => Promise<void>;
  onStop: () => void;
  onClear: () => void;
  onNewConversation: () => void;
  onSelectAssistant: (assistantId: string) => void;
  onSelectSource: (assistantId: string, sourceId: string) => void;
}

export function ChatPanel({
  messages,
  selectedAssistantId,
  selectedSourceId,
  isGenerating,
  canAsk,
  disabledReason,
  knowledgeEmpty,
  onSend,
  onStop,
  onClear,
  onNewConversation,
  onSelectAssistant,
  onSelectSource,
}: ChatPanelProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const latestUserRef = useRef<HTMLDivElement>(null);
  const stickToBottomRef = useRef(true);
  const priorCountRef = useRef(messages.length);
  const positionedRef = useRef(false);
  const latestUserId = [...messages]
    .reverse()
    .find(({ role }) => role === "user")?.id;
  const latestAnswer = [...messages]
    .reverse()
    .find(({ role }) => role === "assistant");

  useEffect(() => {
    const messageCountChanged = messages.length !== priorCountRef.current;
    if (messageCountChanged) {
      stickToBottomRef.current = true;
      priorCountRef.current = messages.length;
    }
    if (
      latestAnswer?.role === "assistant" &&
      latestAnswer.status !== "streaming"
    ) {
      if (!positionedRef.current || messageCountChanged) {
        positionedRef.current = true;
        const scrollIntoView = latestUserRef.current?.scrollIntoView;
        if (typeof scrollIntoView === "function") {
          scrollIntoView.call(latestUserRef.current, { block: "start" });
        }
      }
      return;
    }
    if (!positionedRef.current || messageCountChanged) {
      positionedRef.current = true;
      const scrollIntoView = latestUserRef.current?.scrollIntoView;
      if (typeof scrollIntoView === "function") {
        scrollIntoView.call(latestUserRef.current, { block: "start" });
      }
      return;
    }
    if (stickToBottomRef.current) {
      const scrollIntoView = endRef.current?.scrollIntoView;
      if (typeof scrollIntoView === "function") {
        scrollIntoView.call(endRef.current, { block: "end" });
      }
    }
  }, [messages, latestAnswer]);

  return (
    <main aria-label="问答工作区" className="panel-shell chat-panel min-h-0">
      <div className="flex h-14 shrink-0 items-center border-b border-border px-5">
        <div>
          <h2 className="text-[13px] font-semibold text-text-primary">
            当前对话
          </h2>
          <p className="font-data text-[9px] uppercase tracking-[0.1em] text-text-muted">
            bounded context · native SSE
          </p>
        </div>
        <span className="ml-auto hidden font-data text-[10px] text-text-muted sm:block">
          {Math.floor(messages.length / 2)} 轮问答
        </span>
        <div className="ml-3 flex items-center gap-1 border-l border-border pl-3">
          <button
            type="button"
            onClick={onNewConversation}
            className="inline-flex h-8 items-center gap-1.5 rounded-control px-2.5 text-[11px] font-medium text-primary transition-colors hover:bg-primary-muted focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-primary"
          >
            <MessageSquarePlus aria-hidden="true" className="size-3.5" />
            新对话
          </button>
          <button
            type="button"
            onClick={onClear}
            aria-label="清空当前对话"
            className="grid size-8 place-items-center rounded-control text-text-muted transition-colors hover:bg-danger-muted hover:text-danger focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-danger"
          >
            <Trash2 aria-hidden="true" className="size-3.5" />
          </button>
        </div>
      </div>

      <div
        ref={scrollRef}
        className="chat-scroll min-h-0 flex-1 overflow-y-auto px-6 py-5"
        onScroll={() => {
          const element = scrollRef.current;
          if (!element) return;
          const remaining =
            element.scrollHeight - element.scrollTop - element.clientHeight;
          stickToBottomRef.current = remaining < 96;
        }}
      >
        {knowledgeEmpty && messages.length > 0 ? (
          <div className="knowledge-empty-banner" role="status">
            <FileUp aria-hidden="true" className="size-4" />
            <div>
              <strong>当前知识库为空</strong>
              <p>历史回答已保留；上传文档后可以继续提问。</p>
            </div>
          </div>
        ) : null}
        {messages.length === 0 ? (
          knowledgeEmpty ? (
            <div className="chat-welcome">
              <div className="chat-welcome-mark">
                <FileUp aria-hidden="true" className="size-5" />
              </div>
              <p className="section-eyebrow text-primary">Knowledge required</p>
              <h3>请先上传文档，再开始提问</h3>
              <p>
                在左侧上传 PDF、TXT 或 Markdown。索引完成后，提问区会自动启用。
              </p>
            </div>
          ) : (
            <div className="chat-welcome">
              <div className="chat-welcome-mark">AI</div>
              <p className="section-eyebrow text-primary">New conversation</p>
              <h3>从知识库开始一段可追溯的问答</h3>
              <p>
                你可以连续追问“它”“这个方案”或“继续解释”。每轮回答的来源都会独立保存，方便随时回看。
              </p>
            </div>
          )
        ) : (
          <div className="mx-auto max-w-[760px]">
            {messages.map((message) =>
              message.role === "user" ? (
                <div
                  key={message.id}
                  ref={message.id === latestUserId ? latestUserRef : undefined}
                  className="scroll-mt-4"
                >
                  <UserMessage message={message} />
                </div>
              ) : (
                <AssistantAnswer
                  key={message.id}
                  message={message}
                  selected={message.id === selectedAssistantId}
                  selectedSourceId={selectedSourceId}
                  onSelectAnswer={onSelectAssistant}
                  onSelectSource={onSelectSource}
                />
              ),
            )}
          </div>
        )}
        <div
          ref={endRef}
          className={isGenerating ? "h-0" : "h-20"}
          aria-hidden="true"
        />
      </div>

      <Composer
        isGenerating={isGenerating}
        disabledReason={canAsk ? null : disabledReason}
        onSend={onSend}
        onStop={onStop}
      />
    </main>
  );
}
