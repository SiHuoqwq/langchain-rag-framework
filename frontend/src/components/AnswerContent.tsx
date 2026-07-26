import { Fragment } from "react";

import { SourceCitation } from "./SourceCitation";

interface AnswerContentProps {
  assistantId: string;
  answer: string;
  sourceIds: Set<string>;
  selectedSourceId: string | null;
  onSelectSource: (assistantId: string, sourceId: string) => void;
}

export function AnswerContent({
  assistantId,
  answer,
  sourceIds,
  selectedSourceId,
  onSelectSource,
}: AnswerContentProps) {
  const lines = answer.split("\n");
  return (
    <div className="answer-prose">
      {lines.map((line, index) => {
        const key = `${index}-${line.slice(0, 20)}`;
        if (!line.trim()) {
          return <div key={key} className="h-2" aria-hidden="true" />;
        }
        if (line.startsWith("## ")) {
          return <h4 key={key}>{line.slice(3)}</h4>;
        }
        if (line.startsWith("- ")) {
          return (
            <div key={key} className="answer-list-row">
              <span className="answer-list-dot" aria-hidden="true" />
              <p>
                {renderInline(
                  line.slice(2),
                  assistantId,
                  sourceIds,
                  selectedSourceId,
                  onSelectSource,
                )}
              </p>
            </div>
          );
        }
        return (
          <p key={key}>
            {renderInline(
              line,
              assistantId,
              sourceIds,
              selectedSourceId,
              onSelectSource,
            )}
          </p>
        );
      })}
    </div>
  );
}

function renderInline(
  text: string,
  assistantId: string,
  sourceIds: Set<string>,
  selectedSourceId: string | null,
  onSelectSource: (assistantId: string, sourceId: string) => void,
) {
  return text
    .split(/(\[S\d+\]|\*\*[^*]+\*\*)/g)
    .filter(Boolean)
    .map((part, index) => {
      const citation = part.match(/^\[(S\d+)\]$/)?.[1];
      if (citation && sourceIds.has(citation)) {
        return (
          <SourceCitation
            key={`${citation}-${index}`}
            assistantId={assistantId}
            sourceId={citation}
            selected={selectedSourceId === citation}
            onSelect={onSelectSource}
          />
        );
      }
      if (part.startsWith("**") && part.endsWith("**")) {
        return <strong key={`${part}-${index}`}>{part.slice(2, -2)}</strong>;
      }
      return <Fragment key={`${part}-${index}`}>{part}</Fragment>;
    });
}
