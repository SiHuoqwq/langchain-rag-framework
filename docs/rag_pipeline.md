# RAG Pipeline

## 摄入 Pipeline

```text
PDF / TXT / Markdown
    ↓
Document Loader
    ↓
Document Preprocessing
    ↓
RecursiveCharacterTextSplitter
    ↓
Embedding Input Validation
    ↓
Hugging Face Embedding
    ↓
Chroma VectorStore
```

清洗必须发生在切分之前。异常换行和空白会改变 Chunk 边界，也会破坏 `chunk_overlap` 的意义。当前默认值是：

- `chunk_size=450` Python 字符
- `chunk_overlap=80` Python 字符
- 默认模型最大长度：512 Token
- 默认模型向量维度：512

450/80 是针对当前 `BAAI/bge-small-zh-v1.5` 的安全起点，不是所有模型和语料的通用最优值。

当前显式 separator 优先级为：

```text
"\n\n"
"\n"
r"[。！？；]"
r"[.!?]\s+"
" "
""
```

`is_separator_regex=True` 让中文 `。！？；` 共享一个递归层级，也让英文 `. ! ?` 加后续空白共享一个层级。`keep_separator="end"` 把句末标点保留在前一句，避免标点丢失或被错误移动到下一句。Markdown 空行和换行仍优先于句子边界，最后的空字符串保证超长单句可以退回字符级切分。

## Overlap 语义

`chunk_overlap=80` 是字符长度预算，不是固定窗口复制。`RecursiveCharacterTextSplitter` 在合并 separator 片段时整段回退，因此：

- 多个短句组成的长段落通常可以保留一个或多个短句作为非零 overlap。
- 一个 separator 片段本身大于 80 字符时，可能被整体移除。
- 自然段落边界可以保持零 overlap。
- 验收重点是自然边界、Token 安全和重复率，而不是每个边界恰好重复 80 字符。

## 预处理

Cleaner 会复制 `Document`，不修改 Loader 返回的原对象。它会统一 `\r\n` / `\r` 为 `\n`，去除行首尾多余空白，压缩连续普通空格和过多空行，并在 Metadata 中记录：

```python
{
    "original_length": ...,
    "cleaned_length": ...,
    "preprocessed": True,
}
```

Validator 分离 `accepted_documents` 和 `rejected_documents`。一个页面失败不会让整批文档崩溃。

## Token 校验

Text Splitter 使用字符数，而 Embedding 模型使用 Token 数。中文通常比英文产生更多 Token，因此字符数相同不代表输入成本和截断风险相同。

`validate_embedding_inputs()` 使用模型对应 Tokenizer 统计输入，并在超长时抛出 `EmbeddingInputTooLongError`。系统拒绝超长 Chunk，不自动截断，也不自动二次切分。

修改 Splitter 策略后，现有 Chroma 仍保存旧 Chunk。使用 `scripts/diagnose_chunking.py` 做只读对比，并通过 `scripts/reindex_knowledge_base.py --apply` 显式构建、验证、备份和切换索引；应用启动不会自动重建或删除数据。

## Chunk Metadata

每个 Chunk 保留来源 Metadata，并增加：

- `chunk_index`：同一原始 Document 内的顺序。
- `start_index`：Chunk 在清洗后原文中的起始位置。
- `document_key`：文档生命周期标识。

这些字段用于来源追踪、更新旧版本和删除过期 Chunk。

## 向量存储

Chroma 使用确定性 Chunk ID：

```text
source + page + chunk_index + start_index + page_content hash
```

哈希使用 SHA-256。重复导入相同 Chunk 会 Upsert，不会无限增加记录。文件更新时 Service 先写新版本，成功后删除旧 ID。

## 检索

默认策略是 Similarity Search（相似度检索）。MMR（最大边际相关性）是可选策略，用于减少高度重复 Chunk。

当前公开的自定义带分数接口使用 Chroma cosine distance（余弦距离）：

```text
distance 越小越相关
distance <= RETRIEVER_MAX_DISTANCE
```

MMR 不启用无法解释的距离阈值。阈值应通过 Evaluation Dataset（评估数据集）校准。

## RAG Chain

RAG Chain 使用 LCEL（LangChain Expression Language）组合：

```text
Retriever → Context Formatter → Prompt → DeepSeek → StrOutputParser
```

Context Formatter 有字符预算，且会对文档内容和用户问题做 Prompt Injection（提示词注入）边界处理。最终返回 `RagResult`，而不是只返回字符串。

## Web UI

Streamlit 页面只负责交互和展示。`AppRuntime` 通过 `st.cache_resource` 复用模型、Chroma 和 Service；UI 不直接创建基础设施、不拼 Prompt，也不把聊天历史传入 Chain。
