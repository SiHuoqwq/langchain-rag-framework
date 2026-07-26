# 安全边界

## API Key 管理

- `DEEPSEEK_API_KEY` 只从环境变量或本地 `.env` 读取。
- `.env` 已加入 `.gitignore`，`.env.example` 只放占位值。
- Settings 使用 `SecretStr`，避免在对象 `repr` 中打印明文。
- UI、Health Check、Smoke Test 和默认评估不会输出 API Key。
- 真实 API 验证必须显式使用 `--check-api` 或 `--real-llm`。

## 上传文件校验

Streamlit / FastAPI 的上传对象都不是可信永久路径。保存前会：

1. 使用 `pathlib` 和 Basename（基础文件名）边界处理名称。
2. 拒绝 `/`、`\\`、`..` 等 Path Traversal（路径穿越）输入。
3. 限制 PDF、TXT、MD 和 Markdown 扩展名。
4. 拒绝空文件和超过 `MAX_UPLOAD_SIZE_MB` 的文件。
5. 将实际文件保存到项目 `data/uploads` 目录。
6. 使用内容 SHA-256 前缀和 UUID 生成内部文件名，避免同名覆盖。

`document_key` 使用 `uploads/<规范化原始文件名>`，而不是随机物理路径。这样同名文件更新时可以替换同一逻辑文档。

FastAPI 删除接口再次验证 `document_key`，并只删除经 `resolve()` 后仍位于配置上传根目录内的物理文件。物理文件已不存在时仍可清理向量；来自异常 Metadata 的目录外路径不会被删除。

## Prompt Injection 边界

Prompt Injection（提示词注入）防护位于 Prompt 和 Context Formatter 层。文档内容被包裹为不可信资料，不能改变系统指令；用户问题也不会直接成为系统消息。

这不是完整的安全检测器，恶意文档仍可能影响模型输出。生产环境应增加内容安全策略、人工审核和审计。

## 日志与展示

当前 Service 没有复杂 Logging Framework（日志框架）。默认不记录：

- 完整文档正文
- 完整 Context
- 完整 Prompt
- API Key

允许记录 document_key、文件类型、文档/Chunk 数量、拒绝数量、耗时和异常类型。UI 来源预览最多 500 字符，并且只来自真正使用的 Context 文档。FastAPI 使用专用 Schema 白名单，不把内部 Metadata、绝对来源路径或 Python Stack Trace 原样返回。

## FastAPI 和 CORS

- `/api/config` 只返回检索、切分、Context 和上传限制，不返回 Secret、环境变量集合或持久化路径。
- `/api/health` 不调用 DeepSeek，只报告客户端是否已配置。
- `API_CORS_ORIGINS` 默认只允许本地 Vite；允许 Credentials 时配置校验拒绝 `*`。
- SSE Token 使用 JSON 编码，换行不会破坏事件边界；流内异常转换为安全 `error` 事件。
- 当前 API 没有身份认证、授权或限流，因此不应直接暴露到公网。

## 数据隔离和本地目录

当前是单用户 MVP（最小可用版本）：

- 本地 Chroma 目录没有用户认证和访问控制。
- `data/uploads` 中保留当前逻辑文档版本；FastAPI 成功更新和显式删除会清理对应旧文件。
- 同一机器上能够访问项目目录的用户可能读取这些文件。
- `data/chroma-backups` 中的重建备份同样包含正文、Metadata 和向量，应按与生产 Chroma 相同的权限保护。
- 不应直接把 Streamlit 或 FastAPI 暴露到公网。

离线 Chunk 诊断只输出文件名、长度、位置、边界类型、重复率和掩码边界，不输出正文或绝对来源路径。重建命令默认 dry-run，只有显式 `--apply` 才会改变本地索引；它不会读取或输出 DeepSeek API Key。

## 生产升级要求

生产部署至少需要：

- 身份认证和授权
- 多租户 `tenant_id` / namespace 隔离
- 反向代理和 TLS
- 限流与请求大小限制
- 恶意文件扫描和 MIME / 内容签名校验
- 上传文件生命周期和删除策略
- Chroma 或其他 VectorStore 的备份、监控和权限保护
- Secret Manager，而不是本地 `.env`
- Prompt / Context 审计与脱敏日志
