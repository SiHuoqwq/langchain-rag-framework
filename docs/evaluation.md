# RAG Evaluation

## 当前评估方式

评估数据位于 [`tests/fixtures/evaluation_dataset.json`](../tests/fixtures/evaluation_dataset.json)，当前包含 10 条确定性测试数据，覆盖：

- 精确事实问题
- 跨句信息问题
- 相似概念问题
- 中英文混合问题
- 容易命中相似错误文档的问题
- 知识库外问题

运行：

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_rag.py
```

评估脚本使用确定性 Fake Embedding、临时 Chroma 和 Fake Chat Model，不读取 API Key，不下载模型，不污染 `data/chroma`。

## 指标定义与分母

脚本对每个指标都输出 `numerator / denominator = decimal value`。例如：

```text
Retrieval Hit Rate: 8/9 = 0.889
```

当 `denominator=0` 时输出 `0/0 = N/A`，不把“不适用”伪装成 `0.000`。

### Retrieval Hit Rate（检索命中率）

当前定义为：预期 `document_key` 是否排在返回结果第一位。它只统计
`should_refuse=false`（允许回答）的样本，分母是可回答 Case 数。

### Top-K Hit Rate（Top-K 命中率）

预期 `document_key` 是否出现在请求的前 K 个检索结果中。它只统计
`should_refuse=false` 的样本，分母是可回答 Case 数。

### Refusal Accuracy（拒答准确率）

它只统计 `should_refuse=true`（应拒答）的样本，分子是其中实际拒答的数量，
分母是应拒答 Case 数。它衡量拒答召回，不代表所有路由决策都正确。

### Decision Accuracy（决策准确率）

`should_refuse` 与 `refused_due_to_no_context` 是否一致。它以全部 Case 为分母，
同时包含可回答和应拒答样本。

### Source Accuracy（来源准确率）

预期 `document_key` 是否出现在 `RagResult.sources` 中。它只统计
`should_refuse=false` 的样本，分母是可回答 Case 数。

### Keyword Coverage（关键词覆盖率）

预期关键词出现在答案字符串中的比例。它只统计 `should_refuse=false` 的样本，
分子是每个可回答 Case 的关键词覆盖比例之和，分母是可回答 Case 数。
它只能表示关键词覆盖，不能代表完整答案正确率、事实完整性或推理质量。

## 当前基线

当前 fixture 有 10 条 Case，其中 9 条 `should_refuse=false`，1 条
`should_refuse=true`。当前默认确定性配置下，脚本输出：

```text
Retrieval Hit Rate: 8/9 = 0.889
Top-K Hit Rate: 8/9 = 0.889
Refusal Accuracy: 1/1 = 1.000
Decision Accuracy: 9/10 = 0.900
Source Accuracy: 8/9 = 0.889
Keyword Coverage: 8/9 = 0.889
```

因此 `0.889` 的实际分子是 8、分母是 9：9 条可回答问题中有 8 条命中，
而不是用全部 10 条 Case 作分母。之前的 `Refusal Accuracy: 0.900` 实际上是
全部 Case 的拒答决策一致率，现已改名为 `Decision Accuracy`，避免语义混淆。

这个结果用于暴露检索和拒答边界，不是生产质量承诺。当前数据集很小，且 Fake Embedding 只表达少量人工规则。

## 后续评估方向

进入真实业务前，需要：

1. 使用业务人员标注的 Question / Expected Source / Expected Answer 数据。
2. 分别评估中文、英文、表格、长文档和跨文档问题。
3. 比较不同 `chunk_size`、`chunk_overlap`、`top_k` 和距离阈值。
4. 增加拒答误拒和漏拒案例。
5. 单独评估来源准确率和答案事实一致性。
6. 对真实 LLM 使用固定测试集和人工复核，避免把模型偶然输出当作检索能力。

Chunk 参数、Top-K 和阈值都应通过评估数据调整，而不是凭经验设置一个所谓最佳值。
