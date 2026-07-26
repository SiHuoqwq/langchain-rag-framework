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
import {
  FakeWorkbenchBackend,
  initialDocument,
} from "./test/fakeBackend";

describe("fullstack RAG workbench", () => {
  beforeEach(() => {
    sessionStorage.clear();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("loads real health and documents without rendering production mock data", async () => {
    const backend = installBackend();
    render(<App />);

    expect(screen.getByRole("banner")).toHaveTextContent("正在检查");
    expect(await screen.findByText("guide.md")).toBeInTheDocument();

    expect(screen.getByRole("banner")).toHaveTextContent("系统在线");
    expect(screen.getByRole("banner")).toHaveTextContent(/1\s*份文档/);
    expect(screen.getByRole("banner")).toHaveTextContent(/4\s*Chunks/);
    expect(screen.getByRole("banner")).toHaveTextContent("Embedding");
    expect(screen.getByRole("banner")).toHaveTextContent("Chroma");
    expect(screen.getByRole("banner")).toHaveTextContent("LLM");
    expect(
      screen.queryByText("中文文档切分设计说明.md"),
    ).not.toBeInTheDocument();
    expect(backend.fetch).toHaveBeenCalled();
  });

  it("shows an offline status and retry action without crashing the workspace", async () => {
    const backend = new FakeWorkbenchBackend();
    backend.healthNetworkError = true;
    installBackend(backend);
    render(<App />);

    expect(await screen.findByText("后端离线")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "重新检查服务状态" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("main", { name: "问答工作区" }),
    ).toBeInTheDocument();
    expect(await screen.findByText("guide.md")).toBeInTheDocument();
  });

  it("shows a real document-list failure and never falls back to mock documents", async () => {
    const backend = new FakeWorkbenchBackend();
    backend.documentNetworkError = true;
    installBackend(backend);
    render(<App />);

    expect(
      await screen.findByText("文档列表加载失败"),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "重新加载文档" }),
    ).toBeInTheDocument();
    expect(screen.queryByText("guide.md")).not.toBeInTheDocument();
    expect(
      screen.queryByText("中文文档切分设计说明.md"),
    ).not.toBeInTheDocument();
  });

  it("disables chat for an empty knowledge base and sends no request", async () => {
    const backend = installBackend(new FakeWorkbenchBackend([]));
    render(<App />);

    expect(
      await screen.findByText("请先上传文档，再开始提问"),
    ).toBeInTheDocument();
    const composer = screen.getByRole("textbox");
    expect(composer).toBeDisabled();
    expect(composer).toHaveAttribute("placeholder", "请先上传文档");
    expect(backend.chatRequests).toEqual([]);
  });

  it("uploads Markdown, refreshes documents and health, then enables chat", async () => {
    const user = userEvent.setup();
    installBackend(new FakeWorkbenchBackend([]));
    render(<App />);
    await screen.findByText("请先上传文档，再开始提问");

    await user.upload(
      screen.getByLabelText("选择文档上传"),
      new File(["# 新知识"], "new-guide.md", {
        type: "text/markdown",
      }),
    );

    expect(await screen.findByText("new-guide.md")).toBeInTheDocument();
    expect(screen.getByText("文档已加入知识库。")).toBeInTheDocument();
    expect(screen.getByRole("banner")).toHaveTextContent(/1\s*份文档/);
    expect(screen.getByRole("textbox")).toBeEnabled();
  });

  it("shows backend upload errors and rejects unsupported files locally", async () => {
    const user = userEvent.setup({ applyAccept: false });
    const backend = new FakeWorkbenchBackend([]);
    backend.uploadError = {
      code: "DOCUMENT_INGESTION_FAILED",
      message: "文档处理失败，请检查文件内容后重试。",
      status: 422,
    };
    installBackend(backend);
    render(<App />);
    const input = await screen.findByLabelText("选择文档上传");

    await user.upload(
      input,
      new File(["body"], "failed.md", {
        type: "text/markdown",
      }),
    );
    expect(
      await screen.findByText("文档处理失败，请检查文件内容后重试。"),
    ).toBeInTheDocument();

    backend.uploadError = null;
    await user.upload(input, new File(["x"], "program.exe"));
    expect(
      await screen.findByText("仅支持 PDF、TXT、MD 和 Markdown 文件。"),
    ).toBeInTheDocument();
    expect(backend.uploadRequests).toBe(1);
  });

  it("confirms and completes document deletion with refreshed empty state", async () => {
    const user = userEvent.setup();
    installBackend();
    render(<App />);
    await screen.findByText("guide.md");

    await user.click(
      screen.getByRole("button", { name: "删除 guide.md" }),
    );
    expect(screen.getByRole("dialog")).toHaveTextContent("guide.md");
    await user.click(
      screen.getByRole("button", { name: "确认删除文档" }),
    );

    await waitFor(() =>
      expect(
        screen.queryByRole("button", { name: "选择文档 guide.md" }),
      ).not.toBeInTheDocument(),
    );
    expect(
      screen.getByText("请先上传文档，再开始提问"),
    ).toBeInTheDocument();
    expect(screen.getByRole("banner")).toHaveTextContent(/0\s*份文档/);
  });

  it("restores the document UI when deletion fails", async () => {
    const user = userEvent.setup();
    const backend = new FakeWorkbenchBackend();
    backend.deleteError = {
      code: "VECTOR_STORE_UNAVAILABLE",
      message: "向量知识库暂时不可用。",
      status: 503,
    };
    installBackend(backend);
    render(<App />);
    await screen.findByText("guide.md");

    await user.click(
      screen.getByRole("button", { name: "删除 guide.md" }),
    );
    await user.click(
      screen.getByRole("button", { name: "确认删除文档" }),
    );

    expect(
      await screen.findByText("向量知识库暂时不可用。"),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "选择文档 guide.md" }),
    ).toBeInTheDocument();
  });

  it("keeps bounded two-turn SSE history and independent source snapshots", async () => {
    const user = userEvent.setup();
    const backend = installBackend();
    render(<App />);
    const composer = await enabledComposer();

    await user.type(composer, "第一问");
    await user.keyboard("{Enter}");
    await screen.findByText("第1轮真实流式回答");

    await user.type(composer, "继续解释");
    await user.keyboard("{Enter}");
    await screen.findByText("第2轮真实流式回答");

    expect(backend.chatRequests).toHaveLength(2);
    expect(backend.chatRequests[0].history).toEqual([]);
    expect(backend.chatRequests[1].history).toEqual([
      { role: "user", content: "第一问" },
      { role: "assistant", content: "第1轮真实流式回答" },
    ]);
    expect(screen.getAllByLabelText("AI 回答")).toHaveLength(2);

    await user.click(
      screen.getAllByRole("button", { name: "查看本轮来源" })[0],
    );
    expect(
      screen.getByRole("article", { name: "来源 S1" }),
    ).toHaveTextContent("guide.md");
  });

  it("preserves chat after deleting the source document and labels the snapshot", async () => {
    const user = userEvent.setup();
    installBackend();
    render(<App />);
    const composer = await enabledComposer();

    await user.type(composer, "需要证据的问题");
    await user.keyboard("{Enter}");
    await screen.findByText("第1轮真实流式回答");

    await user.click(
      screen.getByRole("button", { name: "删除 guide.md" }),
    );
    await user.click(
      screen.getByRole("button", { name: "确认删除文档" }),
    );

    expect(
      await screen.findByText("当前知识库为空"),
    ).toBeInTheDocument();
    expect(screen.getByRole("textbox")).toHaveAttribute(
      "placeholder",
      "请先上传文档",
    );
    expect(screen.getByText("第1轮真实流式回答")).toBeInTheDocument();
    expect(
      screen.getByText("来源文档已从当前知识库删除"),
    ).toBeInTheDocument();
  });

  it("restores completed messages from sessionStorage on refresh", async () => {
    const user = userEvent.setup();
    const backend = installBackend();
    const firstRender = render(<App />);
    const composer = await enabledComposer();
    await user.type(composer, "刷新前的问题");
    await user.keyboard("{Enter}");
    await screen.findByText("第1轮真实流式回答");
    firstRender.unmount();

    render(<App />);

    expect(
      await screen.findByText("第1轮真实流式回答"),
    ).toBeInTheDocument();
    expect(backend.chatRequests).toHaveLength(1);
  });

  it("still renders seeded portfolio conversations only when tests explicitly seed them", async () => {
    seedDemoConversation();
    installBackend();
    render(<App />);

    expect(await screen.findByText("guide.md")).toBeInTheDocument();
    expect(
      screen.getByText("当前项目使用了哪种中文文档切分策略？"),
    ).toBeInTheDocument();
    expect(screen.getAllByLabelText("AI 回答")).toHaveLength(2);
  });
});

function installBackend(
  backend = new FakeWorkbenchBackend([initialDocument]),
): FakeWorkbenchBackend {
  vi.stubGlobal("fetch", backend.fetch);
  return backend;
}

async function enabledComposer() {
  const composer = screen.getByRole("textbox");
  await waitFor(() => expect(composer).toBeEnabled());
  return composer;
}

function seedDemoConversation() {
  sessionStorage.setItem(
    CHAT_STORAGE_KEY,
    JSON.stringify(demoConversationState),
  );
}
