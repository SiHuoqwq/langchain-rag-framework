# 故障排查

先运行离线健康检查：

```powershell
.\.venv\Scripts\python.exe scripts\health_check.py
```

只有需要验证 DeepSeek 网络时才运行：

```powershell
.\.venv\Scripts\python.exe scripts\health_check.py --check-api
```

## 常见 Error（错误）

| 现象 | 可能原因 | 处理方式 |
|---|---|---|
| `Environment configuration` 失败 | `.env` 缺少 `DEEPSEEK_API_KEY` 或配置格式错误 | 从 `.env.example` 复制配置，确认 Key 存在但不要提交到 Git。 |
| DeepSeek client 创建失败 | Base URL、模型名或 API Key 无效 | 检查 `DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL`，再用 `--check-api` 验证。 |
| DeepSeek API 请求失败 | 网络、额度、鉴权或服务端错误 | 查看异常类型和服务状态；不要把 API Key 放入日志。 |
| FastAPI `/api/health` 返回 503 | Runtime、Embedding 或 Chroma 初始化失败 | 从项目根目录启动，先运行离线 Health Check；响应不会包含底层 Stack Trace。 |
| 浏览器请求被 CORS 拒绝 | 前端 Origin 未列入 `API_CORS_ORIGINS` | 使用英文逗号配置明确来源；启用 Credentials 时不要使用 `*`。 |
| SSE 提前收到 `error` 事件 | 检索、Chroma 或 DeepSeek 流式调用失败 | 检查事件中的安全错误码与服务器异常类型日志，不记录 Prompt 或文档全文。 |
| Embedding 模型首次加载失败 | Hugging Face 网络、缓存或磁盘空间问题 | 先确认网络和缓存目录，再重新运行；健康检查默认只接受本地缓存。 |
| `EmbeddingInputTooLongError` | Chunk Token 数超过模型上限 | 减小 `TEXT_SPLITTER_CHUNK_SIZE`，重新运行输入校验；系统不会静默截断。 |
| 配置了 overlap 但某些边界仍为零 | LangChain 按完整 separator 片段回退，或边界本身是自然段落边界 | 运行 `diagnose_chunking.py <文件> --compare-legacy`，检查边界类型、实际 overlap 和重复率；不要假定每个边界固定重复 80 字符。 |
| Chroma 文件句柄占用 | 进程或测试没有关闭 ChromaStore | 退出 Streamlit / Python 进程，再确认 `AppRuntime.close()` 或测试 `finally` 执行。 |
| Collection 模型不匹配 | 复用了不同 Embedding 模型或维度 | 使用相同 `EMBEDDING_MODEL_NAME`，不同模型使用新的 Collection。 |
| PDF 提取为空 | PDF 是扫描版、字体编码异常或文件损坏 | 使用可复制文本的 PDF；扫描版需要未来 OCR，不属于当前实现。 |
| 没有检索结果 | Collection 为空、过滤条件错误或距离阈值过严 | 运行知识库检查脚本，确认 Chunk 数、Metadata 和 `RETRIEVER_MAX_DISTANCE`。 |
| Streamlit 端口占用 | 另一个 Streamlit 进程正在监听默认端口 | 使用 `--server.port 8502` 或关闭旧进程。 |
| `pip check` 失败 | 依赖版本冲突 | 使用项目 `.venv`，按照 `pyproject.toml` 重新安装固定版本。 |

## 常见 Warning（警告）

| 警告 | 含义 | 是否立即影响功能 |
|---|---|---|
| Chroma Telemetry 警告 | Chroma 0.5.23 与当前遥测依赖的兼容性提示 | 通常不影响本地查询；项目关闭了 Chroma anonymized telemetry。 |
| Pydantic `model_fields` 弃用警告 | LangChain / Chroma 旧版本访问了 Pydantic 新属性 | 当前通常不阻塞功能；升级前必须重新验证 LangChain 版本兼容性。 |
| Streamlit missing `ScriptRunContext` | 在 AppTest 或裸 Python 进程中运行 Streamlit 组件 | 页面真实启动时通常不会出现；测试可忽略。 |
| 首次模型下载提示 | Hugging Face 正在建立本地缓存 | 首次加载较慢，确认磁盘空间和网络即可。 |

## 安全排查原则

- 不要把完整异常堆栈、API Key、Prompt 或文档正文贴到公开 Issue。
- 记录异常类型、Collection 名称、document_key 和计数即可。
- 上传失败后检查 `data/uploads` 是否保留了物理文件；当前版本没有自动清理策略。
- 如果 Splitter 策略变化，先关闭应用，运行 `scripts/reindex_knowledge_base.py` 做 dry-run，再显式使用 `--apply`。脚本保留旧索引备份；不要在运行中手工删除 `data/chroma`。
