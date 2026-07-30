# Changelog

## Unreleased

## v0.2.0 - 2026-07-31

- 为 `RecursiveCharacterTextSplitter` 显式增加中英文句末边界，使用 `keep_separator="end"` 保留标点，并保留字符级回退。
- 增加真实中文长段落、超长单句、Markdown 和统一 Loader 路径测试。
- 增加不输出正文的离线 Chunk/Token/Overlap 诊断脚本。
- 增加 dry-run 优先、暂存构建、验证、备份和失败回滚的本地 Chroma 重建脚本。
- 增加独立 FastAPI 应用层，提供健康检查、公开配置、文档生命周期和无状态问答接口。
- 增加有界的轻量多轮上下文：React 当前标签页连续问答、原生 POST SSE、最近 3 轮历史、指代性追问改写、按回答隔离来源快照和 sessionStorage 恢复；不增加服务端会话数据库。
- 增加基于 DeepSeek/LangChain 原生流输出的 SSE 问答，以及集中异常映射和可配置 CORS。
- 增加离线 API、SSE、文档删除和距离阈值测试。
- React 正式运行路径接入 FastAPI 健康检查、公开配置、文档列表、上传与删除，补齐空知识库、离线、失败恢复和已删除来源快照状态；自动化浏览器验收覆盖上传、两轮 SSE、刷新恢复与删除闭环。

## v0.1.0

首个可人工验收的本地 RAG（Retrieval-Augmented Generation，检索增强生成）版本。

### 已实现

- PDF、TXT、Markdown 文档摄入
- 文档预处理与 Embedding 输入验证
- BGE Hugging Face Embedding
- Chroma 持久化向量存储
- Similarity / MMR Retriever
- LCEL RAG Chain
- DeepSeek OpenAI-compatible API 接入
- Streamlit Web UI
- 来源追踪与同名文档更新
- Unit、Integration、E2E 测试与基础本地评估

### 尚未实现

- OCR（光学字符识别）
- Reranker（重排序器）
- Hybrid Search（混合检索）
- Agent（智能代理）
- Conversation Memory（对话记忆）
- 用户认证与多租户隔离

### 发布说明

- 默认自动化测试不联网调用真实 DeepSeek。
- 创建 Tag 前必须完成 [`docs/manual-acceptance.md`](docs/manual-acceptance.md) 中的真实环境人工验收。
