import { ArrowUp, Paperclip } from "lucide-react";

export function Composer() {
  return (
    <form
      className="composer mx-4 mb-4"
      onSubmit={(event) => event.preventDefault()}
    >
      <label htmlFor="question-composer" className="sr-only">
        继续提问
      </label>
      <textarea
        id="question-composer"
        rows={2}
        placeholder="继续追问当前知识库…"
        className="min-h-[48px] min-w-0 flex-1 resize-none bg-transparent py-1 text-[13px] leading-5 text-text-primary outline-none placeholder:text-text-muted"
      />
      <button
        type="button"
        aria-label="添加附件（静态原型）"
        className="composer-icon-button"
      >
        <Paperclip aria-hidden="true" className="size-4" />
      </button>
      <button
        type="submit"
        aria-label="发送问题"
        className="grid size-9 shrink-0 place-items-center rounded-control bg-primary text-white transition-colors hover:bg-primary-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
      >
        <ArrowUp aria-hidden="true" className="size-4" />
      </button>
    </form>
  );
}
