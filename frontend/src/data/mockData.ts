import type {
  AnswerSection,
  EvidenceSource,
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

export const userQuestion =
  "这套系统如何降低中文文档切分时的语义边界断裂？";

export const answerLead =
  "系统没有把重叠理解为机械复制固定长度，而是先让文本在自然语义边界上断开，再由递归合并过程保留合理上下文。这样能同时降低句中截断和无效重复。";

export const answerSections: AnswerSection[] = [
  {
    title: "切分策略",
    points: [
      "优先识别 Markdown 段落和换行，保持标题、列表与正文的结构关系。",
      "随后识别中文句号、问号、感叹号和分号，再处理英文句界。",
      "只有前述边界都无法满足长度限制时，才回退到空格与字符级切分。",
    ],
    citations: ["S1"],
  },
  {
    title: "为什么重叠现在更稳定",
    paragraphs: [
      "当长段落由多个短句组成时，句子会成为可合并的较小单元。LangChain 在生成下一个 Chunk 前，可以保留仍处于 overlap 预算内的末尾句段，因此相邻 Chunk 更容易出现真实的非零重叠。",
      "对于没有标点的超长单句，系统仍会回退到字符级切分。这类边界可能无法保证完整语义，但能够确保处理终止、正文不丢失，并继续满足 Embedding 模型的 Token 上限。",
    ],
    citations: ["S1", "S2"],
  },
  {
    title: "当前参数判断",
    paragraphs: [
      "450 字符与 80 字符重叠适合作为当前知识库的保守默认值：上下文保留约占 18%，没有显示出明显重复膨胀。后续若文档类型发生显著变化，应结合真实问答评估集重新观察召回质量，而不是只依据单个 Chunk 的长度调整。",
    ],
    citations: ["S2"],
  },
];

export const evidenceSources: EvidenceSource[] = [
  {
    id: "S1",
    fileName: "中文文档切分设计说明.md",
    location: "第 2 节",
    chunkLabel: "Chunk 03 · 起始 842",
    excerpt:
      "切分器按照段落、换行、中文句号、问号、感叹号与分号的顺序寻找边界；当自然边界不可用时，才回退到空格和字符级处理。",
    usedInPrompt: true,
    relevance: "高相关",
  },
  {
    id: "S2",
    fileName: "RAG 服务架构与边界.pdf",
    location: "第 6 页",
    chunkLabel: "Chunk 11 · 起始 3140",
    excerpt:
      "默认 Chunk 大小保持为 450 字符，Overlap 为 80 字符。边界质量、Token 分布和重复率应通过离线诊断共同判断。",
    usedInPrompt: true,
    relevance: "高相关",
  },
  {
    id: "S3",
    fileName: "版本验证记录.txt",
    location: "诊断摘要",
    chunkLabel: "Chunk 02 · 起始 466",
    excerpt:
      "现有样本文档未出现超过 512 Token 的 Chunk；无标点长句可以完成字符级回退，且正文顺序保持不变。",
    usedInPrompt: false,
    relevance: "补充证据",
  },
];
