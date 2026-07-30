# LangChain RAG Framework

当前版本：`v0.2.0` 本地验证 Release Candidate（发布候选），不是公开发布。

| 验收边界 | 状态 |
|---|---|
| 自动化非付费门禁 | 已通过（2026-07-31） |
| Fake Provider 浏览器全栈流程 | 已通过（2026-07-31） |
| 真实 DeepSeek 全栈人工验收 | 尚未执行 |
| Push、Tag、GitHub Release、部署 | 尚未执行 |

本地候选覆盖 Streamlit 与 FastAPI/React 两条运行路径。真实 DeepSeek、真实业务数据和
公开部署仍属于后续人工验收范围，不能由 Fake Provider 结果替代。

一个基于 LangChain 的通用本地 RAG（Retrieval-Augmented Generation，检索增强生成）知识库。它支持 PDF、TXT 和 Markdown 摄入，使用本地 BGE Embedding、持久化 Chroma、Similarity / MMR Retriever、LCEL RAG Chain、DeepSeek、Streamlit Web UI 和独立 FastAPI。

当前版本的重点是可替换的模块边界、确定性数据处理、Embedding 输入校验、可追踪文档更新和安全的 Service Layer，而不是固定某个业务知识库。

## 架构

```text
Streamlit Web UI ─┐
                  ├── IngestionService / DocumentService
FastAPI Routers ──┤   └── Loader → Preprocessing → Splitter → Validation → Chroma
                  └── QueryService
                      ├── ConversationContextualizer（仅在指代性追问时改写）
                      └── Retriever → Context → Prompt → DeepSeek → RagResult
```

详细说明见：

- [`docs/architecture.md`](docs/architecture.md)：系统分层、依赖注入和生命周期。
- [`docs/rag_pipeline.md`](docs/rag_pipeline.md)：摄入、向量化、检索和问答链路。
- [`docs/evaluation.md`](docs/evaluation.md)：小样本评估指标和基线。
- [`docs/troubleshooting.md`](docs/troubleshooting.md)：错误、警告和排查方式。
- [`docs/interview-guide.md`](docs/interview-guide.md)：面试讲解和真实实现位置。
- [`docs/security.md`](docs/security.md)：密钥、上传、Prompt 和本地目录安全边界。

## 环境要求

- Python 3.10.11
- Windows PowerShell 示例
- 建议使用项目 `.venv` 虚拟环境

## 安装

```powershell
cd D:\Codex\Projects\langchain-rag-framework
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install -e .
Copy-Item .env.example .env
```

`pyproject.toml` 固定 LangChain 0.3 系列及其兼容的 Chroma、Hugging Face 和 Streamlit 版本。安装后可以运行：

```powershell
python -m pip check
```

## 环境变量

`.env` 不应提交到版本控制。至少配置：

| 变量 | 默认/说明 |
|---|---|
| `DEEPSEEK_API_KEY` | DeepSeek 接口密钥，不写入代码或日志。 |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com`。 |
| `DEEPSEEK_MODEL` | 当前示例默认 `deepseek-v4-pro`。 |
| `EMBEDDING_PROVIDER` | `huggingface`。 |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-small-zh-v1.5`。 |
| `EMBEDDING_DEVICE` | 默认 `cpu`，可显式配置 `cuda`。 |
| `EMBEDDING_NORMALIZE` | 默认 `true`。 |
| `EMBEDDING_BATCH_SIZE` | 正整数，默认 `16`。 |
| `EMBEDDING_CACHE_FOLDER` | 留空使用 Hugging Face 默认缓存。 |
| `CHROMA_PERSIST_DIRECTORY` | `data/chroma`。 |
| `CHROMA_COLLECTION_NAME` | `rag_documents`。 |
| `TEXT_SPLITTER_CHUNK_SIZE` | 默认 `450` 个 Python 字符。 |
| `TEXT_SPLITTER_CHUNK_OVERLAP` | 默认 `80` 个 Python 字符。 |
| `RETRIEVER_SEARCH_TYPE` | `similarity` 或 `mmr`，默认 `similarity`。 |
| `RETRIEVER_TOP_K` | 默认 `4`。 |
| `RETRIEVER_FETCH_K` | MMR 候选数，默认 `20`。 |
| `RETRIEVER_MMR_LAMBDA_MULT` | `[0, 1]`，默认 `0.5`。 |
| `RETRIEVER_MAX_DISTANCE` | 可选 cosine distance 上限，使用 `distance <= value`。 |
| `RAG_MAX_CONTEXT_CHARS` | Context 字符预算，默认 `12000`。 |
| `CHAT_HISTORY_MAX_MESSAGES` | 请求历史消息上限，默认且最多 `6`（最近 3 轮）。 |
| `CHAT_HISTORY_MAX_CHARS` | 请求历史总字符预算，默认且最多 `6000`。 |
| `CHAT_HISTORY_CONTEXTUALIZATION_ENABLED` | 是否为依赖历史的追问生成独立检索问题，默认 `true`。 |
| `MAX_UPLOAD_SIZE_MB` | Streamlit 和 FastAPI 单文件上传上限，默认 `20`。 |
| `API_CORS_ORIGINS` | 允许的浏览器来源，英文逗号分隔；默认 `http://localhost:5173`。 |
| `API_CORS_ALLOW_CREDENTIALS` | 默认 `true`；此时来源列表不能包含 `*`。 |

450/80 是当前 BGE-small-zh 512 Token 模型的安全起点，不是所有模型和语料的通用最优值。Embedding 前仍会执行 Token 长度校验。

### 中英文切分边界

项目继续使用 `RecursiveCharacterTextSplitter`，并显式按以下优先级选择边界：

```text
空行 → 换行 → 中文句末标点 [。！？；] → 英文句末标点 [.!?] + 空白 → 空格 → 字符
```

句末 separator 使用 `keep_separator="end"`，因此标点保留在它终止的句子中。中文和英文句末标点使用正则分组，使同一语言的多种句末标点处于同一个递归层级。`chunk_overlap=80` 是 best-effort（尽力而为）的字符预算：LangChain 会按完整 separator 片段回退，不保证每一组相邻 Chunk 机械重复 80 个字符。自然段落边界仍可能为零 overlap。

## 启动 Web UI

```powershell
cd D:\Codex\Projects\langchain-rag-framework
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

或：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

首次启动可能需要加载本地 BGE 模型。页面支持：

1. 上传 PDF、TXT、MD 或 Markdown。
2. 点击“导入知识库”执行摄入。
3. 查看成功、部分拒绝、拒绝或失败结果。
4. 在“知识问答”中提问。
5. 查看真正进入 Context 的来源。
6. 清空页面对话而不删除 Chroma。

同名文件使用相同 `document_key`，重新上传会替换旧版本 Chunk。上传文件实际保存为 `data/uploads` 下的安全内部名称，不直接使用用户提供的路径。

## 启动 FastAPI

从项目根目录启动：

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --reload
```

默认地址为 `http://127.0.0.1:8000`，OpenAPI 文档位于 `/docs`。所有业务接口使用 `/api` 前缀：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 检查 Embedding、Chroma 和 LLM 配置状态，不调用 DeepSeek。 |
| GET | `/api/config` | 返回前端可公开配置，不包含密钥或服务器路径。 |
| GET | `/api/documents` | 列出逻辑文档。 |
| POST | `/api/documents/upload` | 以 `multipart/form-data` 上传单个 PDF、TXT 或 Markdown。 |
| DELETE | `/api/documents/{document_key}` | 删除逻辑文档的 Chunk 和安全上传文件。 |
| POST | `/api/chat` | 无服务端会话状态；可携带最近 6 条 `user` / `assistant` 历史。 |
| POST | `/api/chat/stream` | 与非流式接口共用历史上下文化和检索逻辑，原生 SSE 输出。 |

两个问答接口共用以下请求结构：

```json
{
  "question": "那它有什么限制？",
  "history": [
    {"role": "user", "content": "当前项目使用哪种切分器？"},
    {"role": "assistant", "content": "使用 RecursiveCharacterTextSplitter。"}
  ],
  "retrieval_mode": "similarity",
  "top_k": 4
}
```

`history` 只允许 `user` 和 `assistant`，未知字段、空内容、超出消息数或字符预算均返回 422。历史是不可信的意图上下文，只用于在“它”“这个方案”“继续解释”等追问中补全检索主题；Retriever 使用改写后的独立问题，最终回答仍只把本轮检索 Context 当作事实证据。本轮无合格 Context 时不会进入最终回答生成。

FastAPI lifespan 创建自己的 `AppRuntime`，与 Streamlit 共享核心 Service 和配置，但不使用 Streamlit Session State 或缓存对象。SSE 的 `token` 数据经过 JSON 编码，结束时发送 `sources` 和 `done`。

## 启动 React 工作台

先在一个终端启动 FastAPI，再在另一个终端启动 Vite：

```powershell
cd D:\Codex\Projects\langchain-rag-framework\frontend
npm install
npm run dev
```

打开 `http://localhost:5173`。开发服务器会把 `/api` 代理到 `http://127.0.0.1:8000`；部署到不同来源时可设置 `VITE_API_BASE_URL`。

React 工作台使用 `fetch + ReadableStream` 消费 POST SSE，支持同页连续问答、停止生成、清空/新对话、按回答保存独立来源快照，以及在 `sessionStorage` 中恢复当前标签页的稳定消息。每次请求只发送最近 3 轮已完成问答的 `role` 和纯文本 `content`，不会发送来源正文、Metadata、错误消息或流式临时状态。当前没有服务端会话表、历史会话列表、跨标签页同步或多用户隔离；关闭标签页后浏览器可以清除这份临时会话。

正式运行路径会从 FastAPI 加载健康状态、公开配置和文档列表，并通过真实接口完成上传、删除和流式问答；API 失败时会明确显示离线或错误状态，不会静默回退到虚假文档。文档为空时提问框保持禁用，上传成功后自动刷新文档与 Chunk 统计并恢复提问。删除文档不会清空当前聊天，旧回答保留自己的来源快照，并标记已从当前知识库删除的来源。

跨源部署时复制 `frontend/.env.example` 为 `frontend/.env.local`，设置 `VITE_API_BASE_URL`，并确保后端 `API_CORS_ORIGINS` 包含 Vite 地址。该变量只应包含 API Origin，不应包含 API Key 或服务器文件路径。

## 测试

默认测试不调用真实 DeepSeek，不下载未授权模型，不污染正式 Chroma：

```powershell
$env:PYTHONPATH="D:\Codex\Projects\langchain-rag-framework\src;D:\Codex\Projects\langchain-rag-framework"
.\.venv\Scripts\python.exe -m compileall -q app src tests
.\.venv\Scripts\python.exe -m unittest discover -s tests\unit -p "test_*.py"
.\.venv\Scripts\python.exe -m unittest discover -s tests\integration -p "test_*.py"
.\.venv\Scripts\python.exe -m unittest discover -s tests\e2e -p "test_*.py"
.\.venv\Scripts\python.exe -m unittest discover -s tests\api -p "test_*.py"
.\.venv\Scripts\python.exe -m pip check
```

真实模型或真实 API 测试只在显式设置对应环境变量或命令行参数时运行。

## 验收脚本

### Health Check

```powershell
.\.venv\Scripts\python.exe scripts\health_check.py
```

检查 Python 版本、配置、Embedding 本地缓存、向量维度、Chroma 目录、Collection 元数据、DeepSeek Client 创建和 `pip check`。默认不调用 API；只有以下命令才进行一次最小网络调用：

```powershell
.\.venv\Scripts\python.exe scripts\health_check.py --check-api
```

如果模型尚未缓存，健康检查默认不会下载；明确允许下载时使用 `--allow-model-download`。

### Release Check

发布前执行本地安全门槛：

```powershell
.\.venv\Scripts\python.exe scripts\release_check.py
```

它会检查 Git 敏感文件、运行时数据、`.env.example`、Python 编译、Unit / Integration /
E2E / FastAPI Test、`pip check`、默认 Health Check、Fake Smoke Test、README 启动命令和文档能力声明。
默认不调用真实 DeepSeek。当前目录如果还不是 Git 仓库，Release Check 会明确失败，
这属于阻止创建 Tag 的发布问题。

真实环境步骤见 [`docs/manual-acceptance.md`](docs/manual-acceptance.md)。自动化评估只使用
10 条本地小型数据集和确定性 Fake 模型，不能替代人工验收，也不能声明真实 DeepSeek Web
测试已经通过。

### Fake Smoke Test

```powershell
.\.venv\Scripts\python.exe scripts\smoke_test.py
```

它使用临时 TXT、Fake Embedding、Fake Chat Model 和临时 Chroma 验证摄入、问答、来源、拒答、同名更新、重新加载和清理。真实 DeepSeek 模式需要显式：

```powershell
.\.venv\Scripts\python.exe scripts\smoke_test.py --real-llm
```

### 知识库检查

```powershell
.\.venv\Scripts\python.exe scripts\inspect_knowledge_base.py
```

默认只输出 Collection 名称、Chunk 数、document_key 数量、文件类型、页范围和 Embedding 配置，不输出正文或完整路径。需要有限预览时最多显示 3 条：

```powershell
.\.venv\Scripts\python.exe scripts\inspect_knowledge_base.py --preview 2
```

### Chunk 离线诊断

对指定 PDF、TXT 或 Markdown 只读统计 Chunk 字符数、BGE Token 数、P50/P90、起始位置、边界类型、相邻实际 overlap、重复率和超长状态：

```powershell
.\.venv\Scripts\python.exe scripts\diagnose_chunking.py data\uploads\<文件名>.md --compare-legacy
```

默认严格使用本地模型缓存，不输出正文或绝对路径。只有明确允许模型下载时才使用 `--allow-model-download`。

### 显式重建 Chroma

Splitter 策略变化后，旧 Chunk ID、边界和向量仍对应旧逻辑，需要显式重建。先关闭 Streamlit，再执行只读预检：

```powershell
.\.venv\Scripts\python.exe scripts\reindex_knowledge_base.py
```

确认文档和 Chunk 计数后才执行：

```powershell
.\.venv\Scripts\python.exe scripts\reindex_knowledge_base.py --apply
```

维护脚本先在独立目录使用现有 `IngestionService` 构建并验证完整索引，再把旧 `data/chroma` 移到被 Git 忽略的 `data/chroma-backups`，最后激活新索引。激活验证失败会恢复旧索引；备份不会被脚本静默删除。

### 基础评估

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_rag.py
```

评估数据集只有 10 条，使用确定性 Fake 模型。它计算 Retrieval Hit Rate、Top-K Hit Rate、Refusal Accuracy、Source Accuracy 和 Keyword Coverage。关键词覆盖率不等于完整答案正确率，当前结果不能代表生产质量。

## 当前已实现能力

- PDF、TXT、Markdown 文档加载。
- 确定性文本清洗和质量校验。
- 带中英文句末边界和字符回退的 Recursive Character Text Splitter，保留 Chunk Metadata。
- BGE Hugging Face Embedding 和 Token 长度诊断。
- Chroma 持久化、确定性 Chunk ID、Upsert 和模型一致性校验。
- Similarity / MMR Retriever、余弦距离阈值和 Metadata Filter。
- 带 Prompt Injection 边界和无 Context 拒答的 LCEL RAG Chain。
- IngestionService、QueryService 和安全的文档更新策略。
- Streamlit 上传、摄入结果、问答、来源预览和 Session State。
- FastAPI 健康检查、公开配置、文档列表/上传/删除、非流式问答和 SSE 流式问答。
- 集中 API 异常映射、显式 CORS 来源和响应 Metadata 白名单。
- Health Check、Fake Smoke Test、知识库检查、E2E 和基础评估。

## 当前限制

- 不支持 OCR、扫描版 PDF 识别、表格恢复和复杂版面解析。
- 不实现 Agent、Tool Calling、Conversation Memory、Reranker 或 Hybrid Search。
- 没有用户登录、权限、多租户或远程数据库。
- Chroma 更新不是完整事务；进程在向量写入与旧 Chunk 清理之间崩溃时仍可能暂时并存新旧数据。
- 默认评估数据规模很小，尚无真实业务标注集。
- Streamlit 和 FastAPI 都没有身份认证，不建议直接暴露到公网。

## 目录结构

```text
langchain-rag-framework/
├── app/
│   ├── streamlit_app.py
│   ├── runtime.py
│   ├── ui_helpers.py
│   └── api/
│       ├── main.py
│       ├── dependencies.py
│       ├── exceptions.py
│       ├── schemas/
│       └── routers/
├── data/
│   ├── chroma/
│   └── uploads/
├── docs/
├── scripts/
├── src/rag/
│   ├── chains/
│   ├── config/
│   ├── document_loaders/
│   ├── embeddings/
│   ├── preprocessing/
│   ├── prompts/
│   ├── retrievers/
│   ├── services/
│   ├── text_splitters/
│   └── vectorstores/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── e2e/
│   ├── api/
│   └── fixtures/
├── .env.example
├── pyproject.toml
└── README.md
```

更多安全和生产升级建议见 [`docs/security.md`](docs/security.md)。
