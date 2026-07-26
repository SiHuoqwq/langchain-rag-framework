import { ApiClientError } from "./client";

export interface UploadLimits {
  supportedFileTypes: string[];
  maxUploadSize: number;
}

const EXTENSION_ALIASES: Record<string, string> = {
  md: "markdown",
  markdown: "markdown",
  pdf: "pdf",
  txt: "txt",
};

export function validateUploadFile(
  file: File,
  limits: UploadLimits,
): void {
  const extension = file.name.split(".").pop()?.toLowerCase() ?? "";
  const normalized = EXTENSION_ALIASES[extension];
  const supported = new Set(
    limits.supportedFileTypes.map((value) =>
      EXTENSION_ALIASES[value.toLowerCase()] ?? value.toLowerCase(),
    ),
  );

  if (!normalized || !supported.has(normalized)) {
    throw new ApiClientError({
      code: "UNSUPPORTED_FILE_TYPE",
      message: "仅支持 PDF、TXT、MD 和 Markdown 文件。",
    });
  }
  if (file.size === 0) {
    throw new ApiClientError({
      code: "EMPTY_FILE",
      message: "文件内容为空，请选择包含正文的文档。",
    });
  }
  if (file.size > limits.maxUploadSize) {
    throw new ApiClientError({
      code: "FILE_TOO_LARGE",
      message: `文件超过 ${formatBytes(limits.maxUploadSize)} 的上传限制。`,
    });
  }
}

function formatBytes(value: number): string {
  if (value >= 1024 * 1024) {
    return `${Math.floor(value / (1024 * 1024))} MB`;
  }
  return `${Math.floor(value / 1024)} KB`;
}
