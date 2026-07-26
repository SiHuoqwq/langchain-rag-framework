interface UserMessageProps {
  question: string;
}

export function UserMessage({ question }: UserMessageProps) {
  return (
    <section aria-label="用户问题" className="mb-6 flex justify-end">
      <div className="max-w-[82%] rounded-[12px_12px_4px_12px] bg-primary-muted px-4 py-3">
        <p className="section-eyebrow text-primary">你的问题</p>
        <p className="mt-1.5 text-[14px] font-medium leading-6 text-text-primary">
          {question}
        </p>
      </div>
    </section>
  );
}
