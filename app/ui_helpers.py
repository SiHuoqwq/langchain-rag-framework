"""Pure helpers for secure uploads and privacy-aware Streamlit rendering."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any, Protocol
import unicodedata
from uuid import uuid4

from rag.chains import RagResult, RagSource


ALLOWED_UPLOAD_SUFFIXES = frozenset({".pdf", ".txt", ".md", ".markdown"})
CONTENT_TYPE_SUFFIXES = {
    "application/pdf": ".pdf",
    "text/plain": ".txt",
    "text/markdown": ".md",
}
WINDOWS_RESERVED_NAMES = {
    "aux",
    "com1",
    "com2",
    "com3",
    "com4",
    "com5",
    "com6",
    "com7",
    "com8",
    "com9",
    "con",
    "lpt1",
    "lpt2",
    "lpt3",
    "lpt4",
    "lpt5",
    "lpt6",
    "lpt7",
    "lpt8",
    "lpt9",
    "nul",
    "prn",
}
_UNSAFE_STEM_CHARACTER = re.compile(r"[^\w.\-]+", flags=re.UNICODE)
_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b", flags=re.IGNORECASE),
    re.compile(
        r"(?i)(api[_ -]?key\s*[:=]\s*)[^\s,;]+",
    ),
)


class UploadValidationError(ValueError):
    """Raised when an uploaded file is unsafe or unsupported."""


class UploadedFileLike(Protocol):
    name: str | None
    type: str | None
    size: int

    def getvalue(self) -> bytes:
        """Return the uploaded bytes without changing the stream cursor."""


@dataclass(frozen=True, slots=True)
class SavedUpload:
    """Safe persisted upload metadata; file content is intentionally omitted."""

    path: Path
    original_filename: str
    document_key: str
    size_bytes: int
    sha256: str


def secure_upload_filename(
    filename: str | None,
    *,
    fallback_extension: str | None = None,
) -> str:
    """Return a safe basename while rejecting path traversal attempts."""

    if filename is None or not str(filename).strip():
        # Streamlit can provide an empty name for synthetic or malformed
        # uploads. Keep a safe, allowed fallback rather than deriving a path
        # from untrusted content; a known MIME type can refine the suffix.
        suffix = validate_upload_extension(fallback_extension or ".txt")
        return f"uploaded-document{suffix}"
    if not isinstance(filename, str):
        raise TypeError("uploaded filename must be a string or None.")

    normalized = unicodedata.normalize("NFKC", filename).strip()
    # Path.name is the boundary; explicit separator checks reject instead of
    # silently accepting a traversal payload after basename extraction.
    basename = Path(normalized).name
    if (
        basename != normalized
        or "/" in normalized
        or "\\" in normalized
        or normalized in {".", ".."}
    ):
        raise UploadValidationError(
            "文件名包含路径信息，请只上传具有普通文件名的文件。"
        )

    suffix = validate_upload_extension(Path(basename).suffix)
    stem = Path(basename).stem
    safe_stem = _UNSAFE_STEM_CHARACTER.sub("-", stem).strip(" .-_")
    if not safe_stem or safe_stem.casefold() in WINDOWS_RESERVED_NAMES:
        safe_stem = "uploaded-document"
    safe_stem = safe_stem[:120].rstrip(" .-_") or "uploaded-document"
    return f"{safe_stem}{suffix}"


def validate_upload_extension(extension: str) -> str:
    """Validate and normalize one allowed upload extension."""

    if not isinstance(extension, str):
        raise TypeError("file extension must be a string.")
    normalized = extension.strip().lower()
    if normalized and not normalized.startswith("."):
        normalized = f".{normalized}"
    if normalized not in ALLOWED_UPLOAD_SUFFIXES:
        supported = ", ".join(sorted(ALLOWED_UPLOAD_SUFFIXES))
        raise UploadValidationError(
            f"不支持该文件格式，仅允许：{supported}。"
        )
    return normalized


def validate_upload_size(size_bytes: int, max_size_mb: int) -> None:
    """Reject empty uploads and files larger than the configured boundary."""

    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int):
        raise TypeError("upload size must be an integer number of bytes.")
    if isinstance(max_size_mb, bool) or not isinstance(max_size_mb, int):
        raise TypeError("max_size_mb must be a positive integer.")
    if max_size_mb <= 0:
        raise ValueError("max_size_mb must be greater than zero.")
    if size_bytes <= 0:
        raise UploadValidationError("空文件不能导入知识库。")
    max_bytes = max_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise UploadValidationError(
            f"文件超过 {max_size_mb} MB 的上传限制。"
        )


def build_document_key(safe_original_filename: str) -> str:
    """Build the stable single-user lifecycle key for one logical upload."""

    normalized = secure_upload_filename(safe_original_filename)
    return f"uploads/{normalized.casefold()}"


def save_uploaded_file(
    uploaded_file: UploadedFileLike,
    upload_directory: str | Path,
    *,
    max_size_mb: int,
) -> SavedUpload:
    """Validate and persist an upload under a collision-resistant filename."""

    if uploaded_file is None:
        raise TypeError("uploaded_file must be provided.")
    fallback_extension = CONTENT_TYPE_SUFFIXES.get(
        str(getattr(uploaded_file, "type", "") or "").lower()
    )
    safe_name = secure_upload_filename(
        getattr(uploaded_file, "name", None),
        fallback_extension=fallback_extension,
    )

    declared_size = getattr(uploaded_file, "size", None)
    validate_upload_size(declared_size, max_size_mb)
    content = uploaded_file.getvalue()
    if not isinstance(content, (bytes, bytearray)):
        raise TypeError("uploaded_file.getvalue() must return bytes.")
    payload = bytes(content)
    validate_upload_size(len(payload), max_size_mb)
    if declared_size != len(payload):
        raise UploadValidationError("上传文件大小校验不一致，请重新选择文件。")

    directory = Path(upload_directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(payload).hexdigest()
    internal_name = f"{digest[:16]}-{uuid4().hex}{Path(safe_name).suffix}"
    target = (directory / internal_name).resolve()
    try:
        target.relative_to(directory)
    except ValueError as exc:  # Defensive invariant; internal_name has no path.
        raise UploadValidationError("无法创建安全的上传文件路径。") from exc

    try:
        with target.open("xb") as output:
            output.write(payload)
    except Exception as exc:
        if target.exists():
            target.unlink(missing_ok=True)
        raise OSError("无法安全保存上传文件。") from exc

    return SavedUpload(
        path=target,
        original_filename=safe_name,
        document_key=build_document_key(safe_name),
        size_bytes=len(payload),
        sha256=digest,
    )


def format_source_title(source: RagSource) -> str:
    """Format a source label without exposing its absolute path."""

    if not isinstance(source, RagSource):
        raise TypeError("source must be a RagSource.")
    candidate = source.source or source.document_key or "未知来源"
    filename = Path(str(candidate).replace("\\", "/")).name or "未知来源"
    details: list[str] = []
    if source.page is not None:
        details.append(f"第 {source.page + 1} 页")
    if source.chunk_index is not None:
        details.append(f"Chunk {source.chunk_index}")
    suffix = f" · {' · '.join(details)}" if details else ""
    return f"[{source.source_id}] {filename}{suffix}"


def get_source_preview(
    result: RagResult,
    source_id: str,
    *,
    max_chars: int = 500,
) -> str | None:
    """Return a bounded preview only from Documents actually used in Context."""

    if not isinstance(result, RagResult):
        raise TypeError("result must be a RagResult.")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")
    match = re.fullmatch(r"S([1-9]\d*)", source_id or "")
    if match is None:
        return None
    index = int(match.group(1)) - 1
    if index >= len(result.used_documents):
        return None
    content = result.used_documents[index].page_content.strip()
    if not content:
        return None
    if len(content) <= max_chars:
        return content
    return f"{content[:max_chars].rstrip()}…"


def redact_sensitive_text(
    value: object,
    *,
    secret_values: tuple[str, ...] = (),
) -> str:
    """Redact known credentials and common API-key patterns from text."""

    sanitized = str(value)
    for secret in secret_values:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub(
            lambda match: (
                f"{match.group(1)}[REDACTED]"
                if match.lastindex
                else "[REDACTED]"
            ),
            sanitized,
        )
    return sanitized


def safe_error_message(
    error: BaseException,
    *,
    secret_values: tuple[str, ...] = (),
) -> str:
    """Return a concise user-facing error without stack traces or secrets."""

    if not isinstance(error, BaseException):
        raise TypeError("error must be an exception.")
    error_types = _exception_chain_type_names(error)
    error_type = error_types[-1]
    if isinstance(error, UploadValidationError):
        message = str(error)
    elif {"ValidationError", "SettingsError"} & set(error_types):
        message = "配置无效或缺少必要配置，请检查 .env 中的模型和 API 设置。"
    elif "EmbeddingInputTooLongError" in error_types:
        message = "文档切分后仍超过 Embedding 模型输入限制，请减小 Chunk Size。"
    elif any("Chroma" in name or "VectorStore" in name for name in error_types):
        message = "向量知识库操作失败，请检查 Chroma 配置和持久化目录。"
    elif {"QueryServiceError", "AuthenticationError"} & set(error_types):
        message = "问答请求失败，请检查 DeepSeek 配置和网络连接。"
    elif {"UnsupportedDocumentTypeError", "PdfReadError"} & set(error_types):
        message = "文档格式不受支持或无法完成解析。"
    elif "IngestionServiceError" in error_types:
        message = "文档导入失败，请检查文件内容、模型和向量库状态。"
    elif "AppRuntimeError" in error_types:
        message = "模型或应用资源加载失败，请检查本地模型、依赖和运行配置。"
    else:
        message = f"操作失败（{error_type}），请检查配置后重试。"
    redacted = redact_sensitive_text(message, secret_values=secret_values)
    return redacted[:400]


def _exception_chain_type_names(error: BaseException) -> list[str]:
    names: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen and len(names) < 12:
        seen.add(id(current))
        names.append(type(current).__name__)
        current = current.__cause__ or current.__context__
    return names


__all__ = [
    "ALLOWED_UPLOAD_SUFFIXES",
    "SavedUpload",
    "UploadValidationError",
    "build_document_key",
    "format_source_title",
    "get_source_preview",
    "redact_sensitive_text",
    "safe_error_message",
    "save_uploaded_file",
    "secure_upload_filename",
    "validate_upload_extension",
    "validate_upload_size",
]
