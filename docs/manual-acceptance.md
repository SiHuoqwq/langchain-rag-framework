# v0.2.0 本地发布候选与真实环境人工验收清单

本轮结果是本地验证的 Release Candidate，不是公开发布。

| 验收边界 | 状态 |
|---|---|
| 自动化非付费门禁 | 已通过（2026-07-31） |
| Fake Provider 浏览器全栈流程 | 已通过（2026-07-31） |
| 真实 DeepSeek 全栈流程 | 尚未验证 |
| Push、Tag、GitHub Release、部署 | 尚未执行 |

## 已知真实性记录

- 第一次使用旧 health check 验证时曾访问正常 Chroma。
- 该检查创建并删除过可写性探针，导致 `data/chroma` 目录时间戳变化。
- Chroma 文件数量、总大小和最新文件写入时间未变化。
- uploads 文件数量、大小和时间未变化。
- 修复后的最终门禁前后，正常 Chroma/uploads 指纹完全一致。
- 后续 release check 已改为临时 Chroma 和 Fake Provider 配置，不再读取正常运行数据。

本清单用于发布前的人工验收（Manual Acceptance）。它不会把本地 Fake Smoke Test
或自动化测试结果当作真实 DeepSeek 验收结果。请使用临时、无权限复用的 API Key，
不要把 Key 写入文档、截图或 Git。

## 准备

- [ ] 确认 Python 版本为 `3.10.11`。
- [ ] 从安全渠道创建一个新的 DeepSeek API Key，并只写入本机 `.env`。
- [ ] 确认 `.env` 已被 `.gitignore` 忽略，验收结束后按密钥管理流程撤销或轮换。
- [ ] 准备一个包含非常识事实的临时测试文件，例如 `验收知识.txt`，不要写入真实公司机密。

## 真实 DeepSeek 链路

在项目根目录执行：

```powershell
cd D:\Codex\Projects\langchain-rag-framework
.\.venv\Scripts\python.exe scripts\health_check.py --check-api
```

- [ ] Health Check 的 DeepSeek API 项通过。
- [ ] 输出没有显示 API Key 或完整请求体。
- [ ] 记录测试时间和模型名称即可，不记录 Key。

## Streamlit 验收

启动页面：

```powershell
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

- [ ] 页面正常打开。
- [ ] 上传 PDF、TXT 或 Markdown 测试文件。
- [ ] 点击“导入知识库”，看到成功或明确的部分拒绝结果。
- [ ] 执行知识库内问答，答案与测试文件事实一致。
- [ ] 执行跨句组合问答，答案能使用同一文件中的多个片段。
- [ ] 执行知识库外问题，页面明确拒答，不编造答案。
- [ ] 答案区域显示来源文件、页码或 Chunk 信息（如果有）。
- [ ] 页面不显示绝对本地路径。
- [ ] 页面不显示 API Key。

## 更新与持久化

- [ ] 使用同名文件修改一个事实后重新上传。
- [ ] 再次提问，返回新事实而不是旧事实。
- [ ] 使用 `inspect_knowledge_base.py` 查看 Chunk 数量没有因重复上传无限增长。
- [ ] 关闭并重新启动 Streamlit。
- [ ] 重启后仍能查询刚才导入的知识。
- [ ] 执行：

  ```powershell
  .\.venv\Scripts\python.exe scripts\inspect_knowledge_base.py
  ```

  确认 `Chunk Count` 为非零，并且 Collection 配置与当前 Embedding 模型一致。

## React 全栈工作台验收

在两个终端分别启动 FastAPI 和 Vite：

```powershell
cd D:\Codex\Projects\langchain-rag-framework
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000

cd D:\Codex\Projects\langchain-rag-framework\frontend
npm run dev
```

- [ ] 空知识库时页面显示上传引导、统计为零且提问框禁用。
- [ ] 上传 Markdown 后文档列表、文档数和 Chunk 数自动刷新。
- [ ] 第一轮问题逐 Token 显示回答，完成后显示来源证据。
- [ ] 使用“它”“这个方案”等指代发送第二轮追问，结果与上一轮主题一致。
- [ ] 选择旧回答后，右侧切换到该回答保存的来源快照。
- [ ] 刷新页面后，当前标签页的已完成消息和来源快照恢复。
- [ ] 生成期间点击停止，界面结束加载且不发送残缺回答作为后续历史。
- [ ] 删除文档后列表和统计归零，聊天保留，旧来源标记为已删除。
- [ ] 临时停止 FastAPI 后，页面显示离线状态且不展示 Mock 文档。
- [ ] 鉴权或额度错误只显示安全消息，浏览器、页面和日志均不显示 API Key。

## 验收记录

| 项目 | 结果 | 备注 |
|---|---|---|
| DeepSeek API 健康检查 | [ ] 通过 / [ ] 失败 | 不记录密钥 |
| 页面启动 | [ ] 通过 / [ ] 失败 | |
| 知识库内问答 | [ ] 通过 / [ ] 失败 | |
| 跨句组合问答 | [ ] 通过 / [ ] 失败 | |
| 知识库外拒答 | [ ] 通过 / [ ] 失败 | |
| 来源显示 | [ ] 通过 / [ ] 失败 | |
| 同名文件更新 | [ ] 通过 / [ ] 失败 | |
| Chroma 重启持久化 | [ ] 通过 / [ ] 失败 | |
| 页面敏感信息检查 | [ ] 通过 / [ ] 失败 | |
| 非零 Chunk 检查 | [ ] 通过 / [ ] 失败 | |

只有在所有必选项通过，并且发布者确认没有敏感数据被纳入版本控制后，才建议进入
未来的公开发布流程。本地 `v0.2.0` 候选不创建 Tag、Release 或部署。
