import {
  Check,
  CircleStop,
  Copy,
  LoaderCircle,
  ShieldAlert,
  TriangleAlert,
} from "lucide-react";
import { useState } from "react";

import type { AssistantChatMessage } from "../chat/types";
import { AnswerContent } from "./AnswerContent";

interface AssistantAnswerProps {
  message: AssistantChatMessage;
  selected: boolean;
  selectedSourceId: string | null;
  onSelectAnswer: (assistantId: string) => void;
  onSelectSource: (assistantId: string, sourceId: string) => void;
}

export function AssistantAnswer({
  message,
  selected,
  selectedSourceId,
  onSelectAnswer,
  onSelectSource,
}: AssistantAnswerProps) {
  const [copied, setCopied] = useState(false);
  const sourceIds = new Set(message.sources.map(({ id }) => id));
  const status = statusPresentation(message);

  async function copyAnswer() {
    if (!message.answer) return;
    try {
      await navigator.clipboard.writeText(message.answer);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1200);
    } catch {
      setCopied(false);
    }
  }

  return (
    <article
      aria-label="AI 回答"
      className={`answer-article answer-turn ${
        selected ? "answer-turn--selected" : ""
      }`}
      onClick={() => onSelectAnswer(message.id)}
    >
      <div className="flex items-center gap-2.5">
        <div className="grid size-7 place-items-center rounded-control bg-primary text-[11px] font-bold text-white">
          AI
        </div>
        <div>
          <h3 className="text-[13px] font-semibold text-text-primary">
            知识库回答
          </h3>
          <p className="font-data text-[9px] uppercase tracking-[0.12em] text-text-muted">
            {message.sources.length
              ? `Grounded in ${message.sources.length} sources`
              : "Evidence-aware response"}
          </p>
        </div>
        <span className={`assistant-status ml-auto ${status.className}`}>
          <status.Icon
            aria-hidden="true"
            className={`size-3 ${message.status === "streaming" ? "animate-spin" : ""}`}
          />
          {status.label}
        </span>
      </div>

      <div className="mt-4">
        {message.status === "streaming" && !message.answer ? (
          <div className="stream-placeholder" role="status">
            <span className="stream-pulse" />
            {message.stage === "retrieving"
              ? "正在检索知识库并准备来源…"
              : "正在生成回答…"}
          </div>
        ) : null}

        {message.answer ? (
          <AnswerContent
            assistantId={message.id}
            answer={message.answer}
            sourceIds={sourceIds}
            selectedSourceId={selected ? selectedSourceId : null}
            onSelectSource={onSelectSource}
          />
        ) : null}

        {message.status === "refused" ? (
          <div className="answer-notice answer-notice--refused">
            <ShieldAlert aria-hidden="true" className="size-4" />
            <div>
              <strong>本轮没有足够依据</strong>
              <p>这是基于证据门槛的系统拒答，不是服务错误。</p>
            </div>
          </div>
        ) : null}

        {message.status === "error" ? (
          <div className="answer-notice answer-notice--error" role="alert">
            <TriangleAlert aria-hidden="true" className="size-4" />
            <div>
              <strong>本轮回答失败</strong>
              <p>{message.errorMessage}</p>
            </div>
          </div>
        ) : null}

        {message.status === "stopped" ? (
          <div className="answer-notice">
            <CircleStop aria-hidden="true" className="size-4" />
            <div>
              <strong>已停止生成</strong>
              <p>已保留停止前收到的内容，本轮不会加入后续对话历史。</p>
            </div>
          </div>
        ) : null}
      </div>

      <div className="mt-5 flex items-center gap-1 border-t border-border pt-3">
        <button
          type="button"
          className="answer-action"
          aria-label="复制回答"
          disabled={!message.answer}
          onClick={(event) => {
            event.stopPropagation();
            void copyAnswer();
          }}
        >
          <Copy aria-hidden="true" className="size-3.5" />
          {copied ? "已复制" : "复制"}
        </button>
        <button
          type="button"
          className="answer-action"
          aria-label="查看本轮来源"
          onClick={(event) => {
            event.stopPropagation();
            onSelectAnswer(message.id);
          }}
        >
          查看来源
        </button>
        <span className="ml-auto font-data text-[9px] text-text-muted">
          {message.elapsedMs === null
            ? "处理中"
            : `${(message.elapsedMs / 1000).toFixed(1)}s`}
          {" · "}
          {message.sources.length} sources
        </span>
      </div>
    </article>
  );
}

function statusPresentation(message: AssistantChatMessage) {
  if (message.status === "streaming") {
    return {
      label: message.answer ? "生成中" : "检索中",
      className: "text-primary",
      Icon: LoaderCircle,
    };
  }
  if (message.status === "complete") {
    return { label: "已完成", className: "text-success", Icon: Check };
  }
  if (message.status === "refused") {
    return { label: "依据不足", className: "text-warning", Icon: ShieldAlert };
  }
  if (message.status === "error") {
    return { label: "失败", className: "text-danger", Icon: TriangleAlert };
  }
  return { label: "已停止", className: "text-text-muted", Icon: CircleStop };
}
