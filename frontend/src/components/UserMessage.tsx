import type { UserChatMessage } from "../chat/types";

interface UserMessageProps {
  message: UserChatMessage;
}

export function UserMessage({ message }: UserMessageProps) {
  return (
    <section aria-label="用户问题" className="mb-5 flex justify-end">
      <div className="max-w-[78%] rounded-[12px_12px_4px_12px] border border-primary/10 bg-primary-muted px-4 py-3">
        <p className="section-eyebrow text-primary">你的问题</p>
        <p className="mt-1.5 text-[14px] font-medium leading-6 text-text-primary">
          {message.content}
        </p>
      </div>
    </section>
  );
}
