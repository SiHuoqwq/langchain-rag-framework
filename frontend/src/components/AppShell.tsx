import type { ReactNode } from "react";

import type { SystemStatus } from "../types";
import { TopBar } from "./TopBar";

interface AppShellProps {
  status: SystemStatus;
  onRefreshHealth: () => void;
  knowledge: ReactNode;
  chat: ReactNode;
  evidence: ReactNode;
}

export function AppShell({
  status,
  onRefreshHealth,
  knowledge,
  chat,
  evidence,
}: AppShellProps) {
  return (
    <div className="flex h-dvh min-h-[700px] flex-col overflow-hidden bg-canvas text-text-primary">
      <TopBar status={status} onRefresh={onRefreshHealth} />
      <div className="workspace-grid min-h-0 flex-1 p-4">
        {knowledge}
        {chat}
        {evidence}
      </div>
    </div>
  );
}
