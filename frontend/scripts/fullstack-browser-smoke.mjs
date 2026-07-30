import playwright from "playwright-core";
import { mkdir, writeFile } from "node:fs/promises";

const { chromium } = playwright;
const requiredEnv = (name) => {
  const value = process.env[name]?.trim();
  if (!value) {
    throw new Error(`Required environment variable ${name} is missing.`);
  }
  return value;
};
const apiBase = requiredEnv("RAG_BROWSER_API_BASE");
const frontendUrl = requiredEnv("RAG_BROWSER_FRONTEND_URL");
const outputDirectory = requiredEnv(
  "RAG_BROWSER_OUTPUT_DIRECTORY",
);
await mkdir(outputDirectory, { recursive: true });

const reset = await fetch(`${apiBase}/api/__test__/reset`, {
  method: "POST",
});
if (!reset.ok) {
  throw new Error(`Fake API reset failed with HTTP ${reset.status}.`);
}

const browser = await chromium.launch({
  executablePath:
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
  headless: true,
});

try {
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 1,
  });
  const page = await context.newPage();
  await page.goto(frontendUrl, { waitUntil: "networkidle" });
  await page
    .getByText("请先上传文档，再开始提问")
    .waitFor();
  const composer = page.getByRole("textbox");
  if (!(await composer.isDisabled())) {
    throw new Error("Composer was enabled for an empty knowledge base.");
  }

  await page.getByLabel("选择文档上传").setInputFiles({
    name: "browser-guide.md",
    mimeType: "text/markdown",
    buffer: Buffer.from(
      "# 全栈联调文档\n当前文档用于验证上传、索引、问答、来源和删除闭环。",
      "utf8",
    ),
  });
  await page.getByText("browser-guide.md").waitFor();
  await page.getByText("文档已加入知识库。").waitFor();
  if (await composer.isDisabled()) {
    throw new Error("Composer stayed disabled after upload.");
  }

  await composer.fill("这份文档主要用于验证什么？");
  await composer.press("Enter");
  await page
    .getByText("根据当前知识库", { exact: false })
    .waitFor();
  await page
    .locator('article[aria-label="来源 S1"]')
    .waitFor();

  await composer.fill("那它为什么需要检查来源？");
  await composer.press("Enter");
  await page
    .getByText(
      "这份文档用于验证上传、检索、来源和多轮追问闭环",
      { exact: false },
    )
    .last()
    .waitFor();
  await page.getByText("第 2 轮证据片段").waitFor();

  const stateResponse = await fetch(
    `${apiBase}/api/__test__/state`,
  );
  const state = await stateResponse.json();
  if (state.query_requests.length !== 2) {
    throw new Error(
      `Expected 2 chat requests, got ${state.query_requests.length}.`,
    );
  }
  if (state.query_requests[0].history.length !== 0) {
    throw new Error("First chat request unexpectedly contained history.");
  }
  const secondHistory = state.query_requests[1].history;
  if (
    secondHistory.length !== 2 ||
    secondHistory[0].content !== "这份文档主要用于验证什么？" ||
    !secondHistory[1].content.includes("根据当前知识库")
  ) {
    throw new Error(
      `Second-turn history is invalid: ${JSON.stringify(secondHistory)}`,
    );
  }

  await page
    .getByRole("button", { name: "查看本轮来源" })
    .first()
    .click();
  await page.getByText("第 1 轮证据片段").waitFor();

  await page.screenshot({
    path: `${outputDirectory}/01-fullstack-ready-1440x900.png`,
    fullPage: false,
  });

  await page.reload({ waitUntil: "networkidle" });
  const restoredAnswers = await page
    .locator('[aria-label="AI 回答"]')
    .count();
  if (restoredAnswers !== 2) {
    throw new Error(
      `Expected 2 restored answers, got ${restoredAnswers}.`,
    );
  }

  await page
    .getByRole("button", { name: "删除 browser-guide.md" })
    .click();
  await page
    .getByRole("button", { name: "确认删除文档" })
    .click();
  await page.getByText("当前知识库为空").waitFor();
  await page
    .getByText("来源文档已从当前知识库删除")
    .waitFor();
  if (!(await composer.isDisabled())) {
    throw new Error("Composer was enabled after deleting the last document.");
  }

  await page.screenshot({
    path: `${outputDirectory}/02-empty-after-delete-1440x900.png`,
    fullPage: false,
  });

  const metrics = await page.evaluate(() => ({
    viewport: {
      width: window.innerWidth,
      height: window.innerHeight,
    },
    document: {
      width: document.documentElement.scrollWidth,
      height: document.documentElement.scrollHeight,
    },
    panels: {
      knowledge:
        document
          .querySelector('[aria-label="知识库"]')
          ?.getBoundingClientRect().width ?? null,
      chat:
        document
          .querySelector('[aria-label="问答工作区"]')
          ?.getBoundingClientRect().width ?? null,
      evidence:
        document
          .querySelector('[aria-label="来源证据"]')
          ?.getBoundingClientRect().width ?? null,
    },
  }));

  console.log(
    JSON.stringify({
      status: "passed",
      uploadedDocumentCount: 1,
      chatRequests: state.query_requests.length,
      secondHistoryMessages: secondHistory.length,
      restoredAnswers,
      finalDocumentCount: 0,
      metrics,
    }),
  );
} finally {
  await browser.close();
}

await writeFile(
  `${outputDirectory}/browser-close.json`,
  JSON.stringify({ closed: true }),
  "utf8",
);
