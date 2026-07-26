import { CheckCircle2 } from "lucide-react";

interface StatusBadgeProps {
  label: string;
  tone?: "success" | "evidence" | "neutral";
}

const toneClasses = {
  success: "bg-success-muted text-success",
  evidence: "bg-evidence-muted text-evidence",
  neutral: "bg-surface-muted text-text-secondary",
};

export function StatusBadge({
  label,
  tone = "neutral",
}: StatusBadgeProps) {
  return (
    <span
      className={`inline-flex min-h-7 items-center gap-1.5 rounded-full px-2.5 font-data text-[11px] font-semibold tracking-[0.01em] ${toneClasses[tone]}`}
    >
      {tone === "success" ? (
        <CheckCircle2 aria-hidden="true" className="size-3.5" />
      ) : null}
      {label}
    </span>
  );
}
