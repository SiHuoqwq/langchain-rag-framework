type Fetcher = (
  input: RequestInfo | URL,
  init?: RequestInit,
) => Promise<Response>;

interface ApiClientErrorOptions {
  code: string;
  message: string;
  status?: number | null;
  details?: unknown;
}

export interface RequestJsonOptions {
  init?: RequestInit;
  fetcher?: Fetcher;
  baseUrl?: string;
  acceptedStatuses?: number[];
}

export class ApiClientError extends Error {
  readonly code: string;
  readonly status: number | null;
  readonly details: unknown;

  constructor({
    code,
    message,
    status = null,
    details = null,
  }: ApiClientErrorOptions) {
    super(message);
    this.name = "ApiClientError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

export function apiUrl(path: string, configuredBase?: string): string {
  const base = (
    configuredBase ??
    import.meta.env.VITE_API_BASE_URL ??
    ""
  ).replace(/\/+$/, "");
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${base}${normalizedPath}`;
}

export async function requestJson<T>(
  path: string,
  options: RequestJsonOptions = {},
): Promise<T> {
  const fetcher = options.fetcher ?? fetch;
  let response: Response;
  try {
    response = await fetcher(apiUrl(path, options.baseUrl), options.init);
  } catch (error) {
    if (isAbortError(error)) {
      throw error;
    }
    throw new ApiClientError({
      code: "NETWORK_ERROR",
      message: "无法连接后端服务，请检查服务是否已启动。",
    });
  }

  const accepted =
    response.ok ||
    options.acceptedStatuses?.includes(response.status) === true;
  if (!accepted) {
    throw await apiErrorFromResponse(response);
  }

  return parseJsonResponse<T>(response);
}

export async function apiErrorFromResponse(
  response: Response,
): Promise<ApiClientError> {
  const payload = await tryParseJson(response);
  if (isRecord(payload) && isRecord(payload.error)) {
    const code =
      typeof payload.error.code === "string"
        ? payload.error.code
        : "HTTP_ERROR";
    const message =
      typeof payload.error.message === "string"
        ? payload.error.message
        : fallbackHttpMessage(response.status);
    return new ApiClientError({
      code,
      message,
      status: response.status,
      details: payload.error.details ?? null,
    });
  }
  return new ApiClientError({
    code: "HTTP_ERROR",
    message: fallbackHttpMessage(response.status),
    status: response.status,
  });
}

async function parseJsonResponse<T>(response: Response): Promise<T> {
  const payload = await tryParseJson(response);
  if (payload === undefined) {
    throw new ApiClientError({
      code: "INVALID_RESPONSE",
      message: "后端返回了无法解析的数据。",
      status: response.status,
    });
  }
  return payload as T;
}

async function tryParseJson(response: Response): Promise<unknown> {
  try {
    const text = await response.text();
    return text ? JSON.parse(text) : undefined;
  } catch {
    return undefined;
  }
}

function fallbackHttpMessage(status: number): string {
  if (status === 401 || status === 403) {
    return "当前请求未获授权，请检查服务配置。";
  }
  if (status >= 500) {
    return "后端服务暂时不可用，请稍后重试。";
  }
  return "请求未能完成，请检查输入后重试。";
}

function isAbortError(error: unknown): boolean {
  return (
    error instanceof DOMException &&
    error.name === "AbortError"
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
