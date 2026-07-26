# 系统架构

## 架构目标

该项目是通用的本地 RAG（Retrieval-Augmented Generation，检索增强生成）框架。它把文档摄入、检索和问答拆成可替换模块，并通过 Service Layer（服务层）向 Streamlit 和 FastAPI 暴露稳定接口。

```mermaid
flowchart LR
    UI["Streamlit Web UI"] --> IS["IngestionService"]
    UI --> QS["QueryService"]
    API["FastAPI Routers"] --> DS["DocumentService"]
    API --> IS
    API --> QS
    IS --> L["Document Loader"]
    L --> P["Preprocessing"]
    P --> S["Text Splitter"]
    S --> V["Embedding Input Validation"]
    V --> E["Embedding Model"]
    E --> C["Chroma VectorStore"]
    QS --> R["Retriever"]
    R --> C
    QS --> RC["LCEL RAG Chain"]
    RC --> PR["Prompt + Context Formatter"]
    PR --> LLM["DeepSeek LLM"]
```

## 系统分层

| 分层 | 真实模块 | 职责 |
|---|---|---|
| UI | `app/streamlit_app.py` | 接收上传和问题，展示结果，不拼 Prompt、不创建底层资源。 |
| API | `app/api/` | 校验 HTTP 请求、依赖注入、Schema 序列化、SSE 和安全异常映射。 |
| Runtime | `app/runtime.py` | 创建 Settings、Embedding、Chroma、Retriever、LLM 和 Service；Streamlit 缓存实例，FastAPI lifespan 独立持有实例。 |
| Service | `src/rag/services/` | 编排摄入、文档生命周期与问答用例，向应用边界隐藏底层步骤。 |
| Chain | `src/rag/chains/`、`src/rag/prompts/` | 格式化 Context，执行无 Context 拒答和 LCEL 调用链。 |
| Retrieval | `src/rag/retrievers/` | 执行 Similarity 或 MMR 检索，处理距离阈值和 Metadata Filter。 |
| Storage | `src/rag/vectorstores/` | 维护 Chroma、确定性 ID、Metadata 和 Embedding 配置一致性。 |
| Ingestion | Loader、Preprocessing、Splitter、Embedding | 把文件转换为安全、可检索的 Chunk。 |

## 模块职责

- Document Loader（文档加载器）：读取 PDF、TXT、Markdown，输出统一 `list[Document]`。
- Preprocessing（预处理）：规范换行和空白，拒绝空文本、过短文本和控制字符比例异常的内容。
- Text Splitter（文本切分器）：使用显式中英文句末 separator、`keep_separator="end"` 和字符回退的 `RecursiveCharacterTextSplitter`，生成带 `chunk_index`、`start_index` 的 Chunk。
- Embedding（文本向量化）：默认使用 `BAAI/bge-small-zh-v1.5`，文档和查询复用同一模型。
- Embedding Input Validation（向量输入校验）：在推理前检查 Token 数，拒绝会被静默截断的 Chunk。
- VectorStore（向量存储）：通过 Chroma 持久化向量、正文和 Metadata。
- Retriever（检索器）：返回与问题最相关的 Chunk；默认 Similarity，MMR 为可选策略。
- RAG Chain（RAG 调用链）：把 Retriever、Context Formatter、Prompt、DeepSeek 组合为 LCEL Runnable。
- Service Layer（服务层）：提供 `ingest_file()`、逻辑文档生命周期、`ask()` 和原生流式问答接口。

## 为什么使用 Dependency Injection

Embedding 模型、Chroma、Retriever 和 LLM 都由 Runtime 创建，再注入 Service。这样做有四个直接收益：

1. Streamlit rerun 不会重新加载模型或数据库，FastAPI 请求也复用 lifespan 资源。
2. 单元测试可以注入 Fake 或 Mock，不访问网络和正式 Chroma。
3. Service 不依赖具体创建方式，未来可以替换远程 Embedding 或 VectorStore。
4. 资源所有权明确：Runtime 负责关闭 VectorStore，Service 只使用它。

## 为什么 UI 不直接调用底层组件

Streamlit 只调用 `ingest_uploaded_file()` 和 `ask_runtime()`；FastAPI Router 只调用注入的 Application/Service。两种边界都不拼 Prompt、不执行切分或直接写 Chroma。

## 文档摄入链路

```text
UploadedFile
-> 安全保存到 data/uploads
-> load_documents
-> preprocess_documents
-> split_documents
-> validate_embedding_inputs
-> add_validated_documents
-> Chroma Upsert
```

被预处理拒绝的 Document 不进入切分；超长 Chunk 不进入 Embedding 或 Chroma。

## 问答链路

```text
Question
-> QueryService
-> Retriever
-> Context Formatter
-> 无 Context 判断
-> ChatPromptTemplate
-> DeepSeek
-> RagResult(answer, sources, used_documents)
```

流式路径复用相同的检索、Context 和拒答逻辑，再消费 LangChain LLM 的原生 `stream()`。它不会先生成完整答案再逐字切割。

## 文档更新策略

每个上传文档具有稳定 `document_key`。Chunk ID 由来源、页码、Chunk 序号、起始位置和正文哈希生成。更新时先写入新 Chunk，写入成功后才删除 `old_ids - new_ids`。新内容无效或写入失败时保留旧数据。

该策略提供轻量更新安全性，但不是完整数据库 Transaction（事务）。删除旧 Chunk 失败时可能暂时同时存在新旧数据，Service 会抛出明确异常。FastAPI 成功替换后会清理旧物理上传版本；删除用例只会删除解析到上传根目录以内的文件。

## 无 Context 拒答

Retriever 返回空列表时，RAG Chain 直接返回固定拒答，不调用 LLM。这样既降低费用，也避免模型在没有知识依据时编造答案。当前拒答能力依赖检索阈值和语料质量，不是事实正确性的完整保证。

## 来源生成

Context Formatter 只选择字符预算内真正发送给 LLM 的 `used_documents`。RAG Chain 按顺序生成 `[S1]`、`[S2]` 来源，并保留 `source`、`document_key`、`page`、`chunk_index`、`start_index` 和可用距离。FastAPI 通过字段白名单返回来源，不暴露内部绝对路径或任意 Metadata。被 Context Budget 排除的文档不会出现在 Sources 中。

## 已知限制

- 单用户、本地嵌入式 Chroma，没有认证、权限或多租户隔离。
- 不支持 OCR，扫描版 PDF 可能提取为空。
- 没有 Reranker、Hybrid Search、Query Rewrite 或多轮记忆。
- Context 使用字符预算，不是模型级精确 Token Budget。
- 文档更新不是完整事务。
- API 与 Streamlit 当前均无身份认证、限流或多租户隔离。
- 真实检索阈值和 Chunk 参数仍需业务标注数据校准。
