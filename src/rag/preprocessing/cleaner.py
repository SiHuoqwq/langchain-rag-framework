"""Non-destructive, deterministic cleanup for LangChain Documents."""

import re
from copy import deepcopy

from langchain_core.documents import Document


_LINE_ENDINGS = re.compile(r"\r\n?")
_MULTIPLE_SPACES = re.compile(r" {2,}")
_FENCED_CODE_MARKER = re.compile(r"^\s*(`{3,}|~{3,})")
_INDENTED_LIST_ITEM = re.compile(r"^([ \t]+)((?:[-+*]|\d+[.)])[ \t]+.*)$")


class DocumentCleaner:
    """Create cleaned Document copies without mutating their sources."""

    def clean(self, document: Document) -> Document:
        """Normalize whitespace and add preprocessing metadata."""

        original_content = document.page_content
        cleaned_content = self._clean_text(original_content)
        metadata = deepcopy(document.metadata)
        metadata.update(
            {
                "original_length": len(original_content),
                "cleaned_length": len(cleaned_content),
                "preprocessed": True,
            }
        )

        return Document(
            id=document.id,
            page_content=cleaned_content,
            metadata=metadata,
        )

    @classmethod
    def _clean_text(cls, text: str) -> str:
        # 将 Windows CRLF/CR 和 Unix LF 统一成 LF（\n）。
        normalized = _LINE_ENDINGS.sub("\n", text)
        cleaned_lines: list[str] = []
        inside_fenced_code = False
        active_fence_character: str | None = None
        outside_blank_line_pending = False

        for line in normalized.split("\n"):
            fence_match = _FENCED_CODE_MARKER.match(line)

            if fence_match:
                fence_character = fence_match.group(1)[0]
                cleaned_line = line.strip()
                cleaned_lines.append(cleaned_line)
                outside_blank_line_pending = False

                if not inside_fenced_code:
                    inside_fenced_code = True
                    active_fence_character = fence_character
                elif fence_character == active_fence_character:
                    inside_fenced_code = False
                    active_fence_character = None
                continue

            if inside_fenced_code:
                # 代码中的缩进和连续空格具有语义，因此只规范换行，不压缩内容。
                cleaned_lines.append(line)
                continue

            indented_list_match = _INDENTED_LIST_ITEM.match(line)
            if indented_list_match:
                indentation, list_content = indented_list_match.groups()
                cleaned_line = indentation + _MULTIPLE_SPACES.sub(
                    " ", list_content.strip()
                )
            elif line.startswith(("    ", "\t")):
                # 保留 Markdown 缩进代码块，避免把代码误清洗成普通段落。
                cleaned_line = line.rstrip()
            else:
                cleaned_line = _MULTIPLE_SPACES.sub(" ", line.strip())

            if cleaned_line:
                cleaned_lines.append(cleaned_line)
                outside_blank_line_pending = False
            elif not outside_blank_line_pending:
                # 段落之间最多保留一个空行，即两个连续换行符。
                cleaned_lines.append("")
                outside_blank_line_pending = True

        return "\n".join(cleaned_lines).strip()


def clean_document(document: Document) -> Document:
    """Clean one Document with the default cleaner."""

    return DocumentCleaner().clean(document)


def clean_documents(documents: list[Document]) -> list[Document]:
    """Clean a Document list without modifying the input Documents."""

    cleaner = DocumentCleaner()
    return [cleaner.clean(document) for document in documents]

