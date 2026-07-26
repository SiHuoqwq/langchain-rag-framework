import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import App from "./App";

describe("RAG workbench representative state", () => {
  it("renders the three-pane completed-answer workspace with real evidence controls", () => {
    render(<App />);

    expect(screen.getByRole("banner")).toHaveTextContent("智能文档问答");
    expect(
      screen.getByRole("complementary", { name: "知识库" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("main", { name: "问答工作区" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("complementary", { name: "来源证据" }),
    ).toBeInTheDocument();
    expect(
      screen.getByText("这套系统如何降低中文文档切分时的语义边界断裂？"),
    ).toBeInTheDocument();
    expect(
      screen.getAllByRole("button", { name: "查看来源 S1" })[0],
    ).toBeEnabled();
    expect(
      screen.getAllByRole("button", { name: "查看来源 S2" })[0],
    ).toBeEnabled();
    expect(screen.getByRole("banner")).toHaveTextContent(/4\s*份文档/);
    expect(screen.getByRole("banner")).toHaveTextContent(/18\s*Chunks/);
  });

  it("moves the selected evidence state when a citation is activated", async () => {
    const user = userEvent.setup();
    render(<App />);

    const sourceOne = screen.getByRole("article", { name: "来源 S1" });
    const sourceTwo = screen.getByRole("article", { name: "来源 S2" });

    expect(sourceOne).toHaveAttribute("aria-current", "true");
    expect(sourceTwo).not.toHaveAttribute("aria-current");

    await user.click(
      screen.getAllByRole("button", { name: "查看来源 S2" })[0],
    );

    expect(sourceOne).not.toHaveAttribute("aria-current");
    expect(sourceTwo).toHaveAttribute("aria-current", "true");
  });
});
