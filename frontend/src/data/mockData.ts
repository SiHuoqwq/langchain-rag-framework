import type { ConversationState, EvidenceSource } from "../chat/types";
import type {
  KnowledgeDocument,
  KnowledgeStats,
  SystemStatus,
} from "../types";

export const systemStatus: SystemStatus = {
  state: "online",
  label: "系统在线",
  knowledgeBase: "中文 RAG 工程知识库",
  documentCount: 4,
  chunkCount: 18,
  model: "BGE · Chroma",
};

export const knowledgeStats: KnowledgeStats = {
  indexedSize: "2.8 MB",
  embeddingModel: "bge-small-zh-v1.5",
  lastIndexedAt: "今天 14:32",
};

export const documents: KnowledgeDocument[] = [
  {
    id: "chunking-guide",
    name: "中文文档切分设计说明.md",
    type: "MD",
    chunkCount: 6,
    updatedAt: "12 分钟前",
    size: "18 KB",
  },
  {
    id: "architecture",
    name: "RAG 服务架构与边界.pdf",
    type: "PDF",
    chunkCount: 5,
    updatedAt: "今天 13:48",
    size: "1.4 MB",
  },
  {
    id: "api-reference",
    name: "FastAPI 接口约定.md",
    type: "MD",
    chunkCount: 4,
    updatedAt: "昨天",
    size: "26 KB",
  },
  {
    id: "release-notes",
    name: "版本验证记录.txt",
    type: "TXT",
    chunkCount: 3,
    updatedAt: "7 月 24 日",
    size: "9 KB",
  },
];

const firstTurnSources: EvidenceSource[] = [
  {
    id: "S1",
    documentKey: "uploads/chunking-guide.md",
    fileName: "中文文档切分设计说明.md",
    page: null,
    chunkIndex: 2,
    startIndex: 466,
    excerpt:
      "切分器依次识别 Markdown 段落、换行、中文句号、问号、感叹号和分号；只有自然边界不可用时，才回退到空格与字符级切分。",
    usedInPrompt: true,
    distance: 0.09,
  },
];

const secondTurnSources: EvidenceSource[] = [
  {
    id: "S1",
    documentKey: "uploads/chunking-guide.md",
    fileName: "中文文档切分设计说明.md",
    page: null,
    chunkIndex: 3,
    startIndex: 842,
    excerpt:
      "当长段落由多个短句组成时，句子会成为可合并的小单元，使递归合并过程更容易在 overlap 预算内保留末尾句段。",
    usedInPrompt: true,
    distance: 0.08,
  },
  {
    id: "S2",
    documentKey: "uploads/architecture.pdf",
    fileName: "RAG 服务架构与边界.pdf",
    page: 6,
    chunkIndex: 11,
    startIndex: 3140,
    excerpt:
      "默认 Chunk 大小为 450 字符，Overlap 为 80 字符。边界质量、Token 分布与重复率需要通过离线诊断共同判断。",
    usedInPrompt: true,
    distance: 0.13,
  },
];

export const demoConversationState: ConversationState = {
  version: 1,
  messages: [
    {
      id: "demo-user-1",
      role: "user",
      content: "当前项目使用了哪种中文文档切分策略？",
      createdAt: "2026-07-27T06:31:00.000Z",
    },
    {
      id: "demo-assistant-1",
      role: "assistant",
      answer:
        "当前使用 **RecursiveCharacterTextSplitter**，并显式加入中文句号、问号、感叹号和分号等自然边界。Markdown 段落与换行仍具有更高优先级；必要时才回退到字符级切分。[S1]",
      sources: firstTurnSources,
      refused: false,
      elapsedMs: 864,
      status: "complete",
      createdAt: "2026-07-27T06:31:01.000Z",
    },
    {
      id: "demo-user-2",
      role: "user",
      content: "那它为什么比只按换行切分更稳定？",
      createdAt: "2026-07-27T06:32:00.000Z",
    },
    {
      id: "demo-assistant-2",
      role: "assistant",
      answer:
        "## 核心原因\n中文长段落通常没有 ASCII 空格。只按换行切分时，一个完整段落可能被迫直接回退到字符级边界，容易在句子中间断开。\n\n## 改进后的行为\n- 先在段落和句子边界组织较小语义单元；\n- 再由 LangChain 合并为目标长度的 Chunk；\n- 相邻短句在合理场景下可以进入 80 字符 overlap 预算。[S1]\n\n当前 450 / 80 的配置约为 18% 字符重叠，整体较克制；无标点超长单句仍可能回退到字符切分，这是保留的安全兜底。[S2]",
      sources: secondTurnSources,
      refused: false,
      elapsedMs: 1240,
      status: "complete",
      createdAt: "2026-07-27T06:32:01.000Z",
    },
  ],
  selectedAssistantId: "demo-assistant-2",
  selectedSourceId: "S1",
};
