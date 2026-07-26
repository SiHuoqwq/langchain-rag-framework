import { Check, Copy, ThumbsDown, ThumbsUp } from "lucide-react";

import type { AnswerSection, EvidenceSource } from "../types";
import { SourceCitation } from "./SourceCitation";

interface AssistantAnswerProps {
  lead: string;
  sections: AnswerSection[];
  selectedSourceId: EvidenceSource["id"];
  onSelectSource: (sourceId: EvidenceSource["id"]) => void;
}

export function AssistantAnswer({
  lead,
  sections,
  selectedSourceId,
  onSelectSource,
}: AssistantAnswerProps) {
  return (
    <article aria-label="AI 回答" className="answer-article">
      <div className="flex items-center gap-2.5">
        <div className="grid size-7 place-items-center rounded-control bg-primary text-[11px] font-bold text-white">
          AI
        </div>
        <div>
          <h3 className="text-[13px] font-semibold text-text-primary">
            知识库回答
          </h3>
          <p className="font-data text-[9px] uppercase tracking-[0.12em] text-text-muted">
            Answer grounded in 2 sources
          </p>
        </div>
        <span className="ml-auto inline-flex items-center gap-1 font-data text-[10px] font-medium text-success">
          <Check aria-hidden="true" className="size-3" />
          已完成
        </span>
      </div>

      <div className="answer-prose mt-5">
        <p className="text-[14px] font-medium leading-7 text-text-primary">
          {lead}{" "}
          <SourceCitation
            sourceId="S1"
            selected={selectedSourceId === "S1"}
            onSelect={onSelectSource}
          />
        </p>

        {sections.map((section) => (
          <section key={section.title} className="mt-5">
            <h4>{section.title}</h4>
            {section.paragraphs?.map((paragraph) => (
              <p key={paragraph}>
                {paragraph}{" "}
                {section.citations?.map((citation) => (
                  <SourceCitation
                    key={`${paragraph}-${citation}`}
                    sourceId={citation}
                    selected={selectedSourceId === citation}
                    onSelect={onSelectSource}
                  />
                ))}
              </p>
            ))}
            {section.points ? (
              <ul>
                {section.points.map((point, index) => (
                  <li key={point}>
                    <span className="list-index">{index + 1}</span>
                    <span>{point}</span>
                  </li>
                ))}
              </ul>
            ) : null}
          </section>
        ))}
      </div>

      <div className="mt-6 flex items-center gap-1 border-t border-border pt-3">
        <button type="button" className="answer-action" aria-label="复制回答">
          <Copy aria-hidden="true" className="size-3.5" />
          复制
        </button>
        <button
          type="button"
          className="answer-icon-action"
          aria-label="回答有帮助"
        >
          <ThumbsUp aria-hidden="true" className="size-3.5" />
        </button>
        <button
          type="button"
          className="answer-icon-action"
          aria-label="回答需要改进"
        >
          <ThumbsDown aria-hidden="true" className="size-3.5" />
        </button>
        <span className="ml-auto font-data text-[9px] text-text-muted">
          1.8s · top_k 4
        </span>
      </div>
    </article>
  );
}
