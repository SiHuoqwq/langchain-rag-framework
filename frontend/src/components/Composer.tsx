import { ArrowUp, Square } from "lucide-react";
import { useState } from "react";

interface ComposerProps {
  isGenerating: boolean;
  disabledReason: string | null;
  onSend: (question: string) => Promise<void>;
  onStop: () => void;
}

export function Composer({
  isGenerating,
  disabledReason,
  onSend,
  onStop,
}: ComposerProps) {
  const [question, setQuestion] = useState("");

  function submit() {
    const value = question.trim();
    if (!value || isGenerating || disabledReason) return;
    setQuestion("");
    void onSend(value);
  }

  return (
    <div className="shrink-0 border-t border-border bg-surface px-4 pb-4 pt-3">
      <form
        className="composer"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        <label htmlFor="question-composer" className="sr-only">
          继续提问
        </label>
        <textarea
          id="question-composer"
          rows={2}
          maxLength={8000}
          value={question}
          disabled={isGenerating || Boolean(disabledReason)}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              submit();
            }
          }}
          placeholder={
            disabledReason ??
            (isGenerating
              ? "正在生成回答，可随时停止"
              : "继续追问当前知识库…")
          }
          className="min-h-[48px] min-w-0 flex-1 resize-none bg-transparent py-1 text-[13px] leading-5 text-text-primary outline-none placeholder:text-text-muted disabled:cursor-not-allowed"
        />
        {isGenerating ? (
          <button
            type="button"
            aria-label="停止生成"
            onClick={onStop}
            className="grid size-9 shrink-0 place-items-center rounded-control border border-danger/30 bg-danger-muted text-danger transition-colors hover:bg-danger/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-danger"
          >
            <Square aria-hidden="true" className="size-3.5 fill-current" />
          </button>
        ) : (
          <button
            type="submit"
            aria-label="发送问题"
            disabled={!question.trim() || Boolean(disabledReason)}
            className="grid size-9 shrink-0 place-items-center rounded-control bg-primary text-white transition-colors hover:bg-primary-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary disabled:cursor-not-allowed disabled:opacity-40"
          >
            <ArrowUp aria-hidden="true" className="size-4" />
          </button>
        )}
      </form>
      <div className="mt-2 flex items-center justify-between px-1 font-data text-[9px] text-text-muted">
        <span>Enter 发送 · Shift + Enter 换行</span>
        <span>
          {disabledReason ?? "自动携带最近 3 轮完整问答"}
        </span>
      </div>
    </div>
  );
}
