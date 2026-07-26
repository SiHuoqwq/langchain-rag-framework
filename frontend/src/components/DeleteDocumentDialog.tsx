import { AlertTriangle, X } from "lucide-react";

interface DeleteDocumentDialogProps {
  fileName: string;
  deleting: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}

export function DeleteDocumentDialog({
  fileName,
  deleting,
  onCancel,
  onConfirm,
}: DeleteDocumentDialogProps) {
  return (
    <div
      className="dialog-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !deleting) {
          onCancel();
        }
      }}
    >
      <section
        role="dialog"
        aria-modal="true"
        aria-labelledby="delete-document-title"
        className="delete-dialog"
      >
        <div className="flex items-start gap-3">
          <div className="grid size-9 shrink-0 place-items-center rounded-control bg-danger-muted text-danger">
            <AlertTriangle aria-hidden="true" className="size-4" />
          </div>
          <div className="min-w-0 flex-1">
            <h2
              id="delete-document-title"
              className="text-[14px] font-semibold text-text-primary"
            >
              删除知识库文档
            </h2>
            <p className="mt-1 text-[12px] leading-5 text-text-secondary">
              将删除文件及其全部向量片段。已有回答会保留，但来源会标记为已删除。
            </p>
          </div>
          <button
            type="button"
            aria-label="关闭删除确认"
            disabled={deleting}
            onClick={onCancel}
            className="grid size-8 place-items-center rounded-control text-text-muted hover:bg-surface-muted focus-visible:outline-2 focus-visible:outline-primary disabled:opacity-40"
          >
            <X aria-hidden="true" className="size-4" />
          </button>
        </div>
        <div className="mt-4 rounded-control border border-border bg-surface-muted px-3 py-2.5">
          <p className="truncate text-[12px] font-medium text-text-primary">
            {fileName}
          </p>
        </div>
        <div className="mt-5 flex justify-end gap-2">
          <button
            type="button"
            disabled={deleting}
            onClick={onCancel}
            className="h-9 rounded-control border border-border px-3 text-[12px] font-medium text-text-secondary hover:bg-surface-muted focus-visible:outline-2 focus-visible:outline-primary disabled:opacity-40"
          >
            取消
          </button>
          <button
            type="button"
            aria-label="确认删除文档"
            disabled={deleting}
            onClick={onConfirm}
            className="h-9 rounded-control bg-danger px-3 text-[12px] font-medium text-white hover:opacity-90 focus-visible:outline-2 focus-visible:outline-danger disabled:cursor-wait disabled:opacity-60"
          >
            {deleting ? "删除中…" : "确认删除"}
          </button>
        </div>
      </section>
    </div>
  );
}
