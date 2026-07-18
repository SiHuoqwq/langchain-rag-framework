# 面试讲解指南

## 一分钟介绍

这是一个基于 LangChain 0.3.15 的通用本地 RAG 知识库。用户上传 PDF、TXT 或 Markdown，系统经过预处理、切分、Token 长度校验和本地 BGE Embedding 后写入持久化 Chroma。查询经过 Retriever 找到来源，再由 LCEL RAG Chain 调用 DeepSeek 生成带来源的结构化 `RagResult`。Streamlit 只负责交互，Runtime 缓存昂贵资源，Service 负责稳定用例编排。

## 技术栈

Python 3.10.11、LangChain 0.3.15、LangChain Core、LangChain Community、LangChain OpenAI 兼容接口、LangChain HuggingFace、Sentence Transformers、BGE、Chroma、Pydantic Settings、python-dotenv 和 Streamlit。

## 高频问题

### 1. 为什么选择 LangChain？

**简洁回答：** 它提供统一的 Document、Embeddings、Retriever、Runnable 和 LCEL 抽象，便于替换组件。

**深入追问：** 项目没有把 LangChain 当作黑盒；Loader、预处理、向量校验、确定性 ID 和 Service 都是自己的边界，LangChain 主要负责协议和可组合调用链。

**实现位置：** `src/rag/`、`src/rag/chains/`。

### 2. 为什么使用 LCEL，而不是 RetrievalQA？

**简洁回答：** LCEL 可以显式表达 Retriever、Context Formatter、Prompt 和 Parser，便于插入拒答、字符预算和来源追踪。

**深入追问：** RetrievalQA 适合快速原型，但这里需要知道哪些文档真正进入 Prompt、如何处理空 Context，以及如何生成 `RagResult`，所以使用自定义 Runnable Chain。

**实现位置：** `src/rag/chains/rag_chain.py`。

### 3. PDF 脏数据如何处理？

**简洁回答：** Loader 后先执行确定性 Cleaner 和 Validator，拒绝空文本、过短文本和控制字符比例过高的内容。

**深入追问：** 当前不做 OCR、表格恢复或智能页眉删除；扫描版 PDF 仍可能为空，需要未来引入 OCR 和 Layout-aware Parsing。

**实现位置：** `src/rag/preprocessing/`。

### 4. 如何降低大模型幻觉？

**简洁回答：** 检索来源、Prompt Grounding、无 Context 拒答和来源返回共同降低幻觉。

**深入追问：** 这不能保证事实正确；还需要业务评估集、来源准确率、答案事实一致性和人工审核。

**实现位置：** `src/rag/chains/`、`src/rag/retrievers/`、`docs/evaluation.md`。

### 5. Chunk Size 和 Chunk Overlap 如何选择？

**简洁回答：** 当前默认 450/80 是针对 BGE-small-zh 512 Token 上限的安全起点。

**深入追问：** Chunk 太大增加截断风险，太小会失去上下文；Overlap 太大增加重复向量和检索冗余。最终应通过标注评估集调参。

**实现位置：** `src/rag/config/settings.py`、`src/rag/text_splitters/`。

### 6. 为什么字符数和 Token 数不同？

**简洁回答：** Text Splitter 按 Python 字符切分，模型按 Token 编码；中文、英文和标点的 Token 化比例不同。

**深入追问：** 所以项目在正式 Embedding 前使用模型 Tokenizer 检查，而不是假设 1000 字符一定安全。

**实现位置：** `src/rag/embeddings/validation.py`。

### 7. 为什么要做 Embedding 输入校验？

**简洁回答：** 避免模型内部静默截断导致向量只代表文档前半段。

**深入追问：** 校验失败是 Fail Fast，返回实际 Token 数、模型上限、source、page 和 chunk_index；系统不自动删除后半段文本。

**实现位置：** `validate_embedding_inputs()`。

### 8. Chroma 如何保证重复导入不重复？

**简洁回答：** 每个 Chunk 使用基于来源、位置和正文哈希的确定性 SHA-256 ID，重复导入执行 Upsert。

**深入追问：** 同一个 Chunk ID 相同，内容变化则 ID 变化；VectorStore 还会检查批次内冲突。

**实现位置：** `src/rag/vectorstores/ids.py`、`chroma_store.py`。

### 9. 文档更新如何删除旧 Chunk？

**简洁回答：** 根据稳定 `document_key` 查询旧 ID，成功写入新 Chunk 后删除 `old_ids - new_ids`。

**深入追问：** 无有效新 Chunk 或写入失败时不删除旧数据；这是一种轻量更新策略，不是完整事务。

**实现位置：** `src/rag/services/ingestion_service.py`。

### 10. Similarity 与 MMR 的区别？

**简洁回答：** Similarity 重点选择最相关 Chunk；MMR 在相关性和多样性之间折中，减少重复结果。

**深入追问：** MMR 不一定优于 Similarity，`lambda_mult` 需要真实评估；当前不为 MMR 伪造可解释的距离阈值。

**实现位置：** `src/rag/retrievers/factory.py`。

### 11. Distance 和 Relevance Score 的区别？

**简洁回答：** 当前 Chroma `similarity_search_with_score()` 返回 cosine distance，越小越相关。

**深入追问：** 自定义接口使用 `distance <= RETRIEVER_MAX_DISTANCE`；没有把它和 LangChain relevance score 的 `>=` 语义混用。

**实现位置：** `src/rag/retrievers/search.py`、`docs/rag_pipeline.md`。

### 12. Prompt Injection 如何防护？

**简洁回答：** Context Formatter 和 Prompt 将文档标记为不可信资料，文档内容不能覆盖系统指令。

**深入追问：** 这是边界防护，不是完整恶意内容检测；生产环境仍需扫描、审核、审计和权限控制。

**实现位置：** `src/rag/prompts/`、`src/rag/chains/context.py`。

### 13. 为什么无 Context 时不调用 LLM？

**简洁回答：** 没有检索依据时调用 LLM 只会增加费用和幻觉风险，因此直接返回固定拒答。

**深入追问：** 该策略依赖检索阈值和评估集，阈值过严会误拒，过松会漏拒。

**实现位置：** `RagChain._build_refusal_result()`。

### 14. Streamlit 如何避免重复加载？

**简洁回答：** `AppRuntime` 使用 `st.cache_resource`，页面 rerun 只重绘 UI。

**深入追问：** UI 不创建底层组件，Service 通过依赖注入复用同一 Embedding、Chroma、Retriever 和 LLM。

**实现位置：** `app/runtime.py`。

### 15. 当前系统有哪些不足？

**简洁回答：** 没有 OCR、Reranker、Hybrid Search、多租户、认证、完整事务和上传清理。

**深入追问：** 评估集只有 10 条确定性样本，不能代表生产质量；还缺少真实标注和端到端监控。

**实现位置：** `docs/architecture.md`、`docs/evaluation.md`。

### 16. 如果进入生产环境会如何升级？

**简洁回答：** 增加认证授权、恶意文件扫描、异步任务、远程或高可用 VectorStore、Secret Manager、监控和业务评估集。

**深入追问：** 还需要租户隔离、版本管理、事务语义、限流、备份、删除合规和 Prompt / Context 审计。

**实现位置：** `docs/security.md` 的生产升级清单。

### 17. 如何验证项目没有只停留在 Demo？

**简洁回答：** 使用 Unit、Integration、E2E、Health Check、Smoke Test 和确定性 Evaluation Dataset 分层验证。

**深入追问：** 默认测试不调用真实 DeepSeek、不下载未授权模型、不污染正式 Chroma；真实 API 通过显式参数开启。

**实现位置：** `tests/`、`tests/e2e/`、`scripts/`。
