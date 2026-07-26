import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from "vitest";
import {
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import App from "./App";
import { CHAT_STORAGE_KEY } from "./chat/storage";
import { demoConversationState } from "./data/mockData";

describe("conversational RAG workbench", () => {
  beforeEach(() => {
    sessionStorage.clear();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders a multi-turn three-pane workspace with per-answer evidence", () => {
    seedDemoConversation();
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
      screen.getByText("当前项目使用了哪种中文文档切分策略？"),
    ).toBeInTheDocument();
    expect(
      screen.getByText("那它为什么比只按换行切分更稳定？"),
    ).toBeInTheDocument();
    expect(screen.getAllByLabelText("AI 回答")).toHaveLength(2);
    expect(screen.getByRole("banner")).toHaveTextContent(/4\s*份文档/);
  });

  it("switches the evidence snapshot when an old answer is selected", async () => {
    const user = userEvent.setup();
    seedDemoConversation();
    render(<App />);

    const sourceTwo = screen.getByRole("article", { name: "来源 S2" });
    expect(sourceTwo).toBeInTheDocument();

    await user.click(screen.getAllByRole("button", { name: "查看本轮来源" })[0]);

    expect(
      screen.getByRole("article", { name: "来源 S1" }),
    ).toHaveTextContent("切分器依次识别 Markdown 段落、换行、中文句号");
    expect(
      screen.queryByRole("article", { name: "来源 S2" }),
    ).not.toBeInTheDocument();
  });

  it("clears the current conversation into a useful welcome state", async () => {
    const user = userEvent.setup();
    seedDemoConversation();
    render(<App />);

    await user.click(screen.getByRole("button", { name: "清空当前对话" }));

    expect(
      screen.getByText("从知识库开始一段可追溯的问答"),
    ).toBeInTheDocument();
    expect(screen.queryByLabelText("AI 回答")).not.toBeInTheDocument();
  });

  it("starts a fresh production page without fabricated conversation history", () => {
    render(<App />);

    expect(
      screen.getByText("从知识库开始一段可追溯的问答"),
    ).toBeInTheDocument();
    expect(screen.queryByLabelText("AI 回答")).not.toBeInTheDocument();
  });

  it("streams two turns and sends only the first completed exchange as history", async () => {
    const user = userEvent.setup();
    const requests: Array<Record<string, unknown>> = [];
    const fetcher = vi.fn(async (
      _input: RequestInfo | URL,
      init?: RequestInit,
    ) => {
      requests.push(JSON.parse(String(init?.body)));
      const turn = requests.length;
      return sseResponse(
        `第${turn}轮回答`,
        `S${turn}`,
      );
    });
    vi.stubGlobal("fetch", fetcher);
    render(<App />);

    const composer = screen.getByRole("textbox");
    await user.type(composer, "第一问");
    await user.keyboard("{Enter}");
    await screen.findByText("第1轮回答");

    await user.type(composer, "继续解释");
    await user.keyboard("{Enter}");
    await screen.findByText("第2轮回答");

    expect(fetcher).toHaveBeenCalledTimes(2);
    expect(requests[0].history).toEqual([]);
    expect(requests[1].history).toEqual([
      { role: "user", content: "第一问" },
      { role: "assistant", content: "第1轮回答" },
    ]);
  });

  it("stops the active request, prevents duplicate input, and aborts on unmount", async () => {
    const user = userEvent.setup();
    let capturedSignal: AbortSignal | undefined;
    const fetcher = vi.fn(
      async (_input: RequestInfo | URL, init?: RequestInit) => {
        capturedSignal = init?.signal as AbortSignal | undefined;
        return new Promise<Response>((_resolve, reject) => {
          capturedSignal?.addEventListener(
            "abort",
            () => reject(new DOMException("aborted", "AbortError")),
            { once: true },
          );
        });
      },
    );
    vi.stubGlobal("fetch", fetcher);
    const rendered = render(<App />);

    const composer = screen.getByRole("textbox");
    await user.type(composer, "需要停止的问题");
    await user.keyboard("{Enter}");
    await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(1));
    expect(composer).toBeDisabled();

    rendered.unmount();

    expect(capturedSignal?.aborted).toBe(true);
  });
});

function seedDemoConversation() {
  sessionStorage.setItem(
    CHAT_STORAGE_KEY,
    JSON.stringify(demoConversationState),
  );
}

function sseResponse(
  answer: string,
  sourceId: string,
): Response {
  const encoder = new TextEncoder();
  const payload = [
    'event: status\ndata: {"stage":"retrieving"}\n\n',
    `event: token\ndata: ${JSON.stringify({ content: answer })}\n\n`,
    `event: sources\ndata: ${JSON.stringify({
      sources: [
        {
          source_id: sourceId,
          document_key: "uploads/guide.md",
          filename: "guide.md",
          page: 1,
          chunk_index: 0,
          start_index: 0,
          content: "脱敏证据",
          used_in_prompt: true,
          distance: 0.12,
        },
      ],
    })}\n\n`,
    'event: done\ndata: {"refused":false,"elapsed_ms":12}\n\n',
  ].join("");
  return new Response(
    new ReadableStream({
      start(controller) {
        controller.enqueue(encoder.encode(payload));
        controller.close();
      },
    }),
    {
      status: 200,
      headers: {
        "Content-Type": "text/event-stream; charset=utf-8",
      },
    },
  );
}
