# Changelog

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
