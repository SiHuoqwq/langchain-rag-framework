"""Deterministic quality validation for cleaned LangChain Documents."""

from langchain_core.documents import Document

from rag.preprocessing.models import ValidationIssue, ValidationResult


DEFAULT_MIN_CONTENT_LENGTH = 20
DEFAULT_MAX_CONTROL_CHAR_RATIO = 0.05
_ALLOWED_NON_PRINTABLE_CHARACTERS = frozenset({"\n", "\t"})


class DocumentValidator:
    """Validate content length and non-printable control-character ratio."""

    def __init__(
        self,
        *,
        min_content_length: int = DEFAULT_MIN_CONTENT_LENGTH,
        max_control_char_ratio: float = DEFAULT_MAX_CONTROL_CHAR_RATIO,
    ) -> None:
        self._validate_configuration(
            min_content_length=min_content_length,
            max_control_char_ratio=max_control_char_ratio,
        )
        self.min_content_length = min_content_length
        self.max_control_char_ratio = max_control_char_ratio

    def validate(self, document: Document) -> ValidationResult:
        """Return detailed validation information instead of a bare boolean."""

        content = document.page_content
        meaningful_content = content.strip()
        content_length = len(meaningful_content)
        control_char_count = sum(
            1 for character in content if self._is_disallowed_character(character)
        )
        control_char_ratio = control_char_count / len(content) if content else 0.0
        issues: list[ValidationIssue] = []

        if not meaningful_content:
            issues.append(
                ValidationIssue(
                    code="empty_content",
                    message="Document content is empty or contains only whitespace.",
                )
            )
        elif content_length < self.min_content_length:
            issues.append(
                ValidationIssue(
                    code="content_too_short",
                    message=(
                        f"Document content length {content_length} is below "
                        f"min_content_length {self.min_content_length}."
                    ),
                )
            )

        if control_char_ratio > self.max_control_char_ratio:
            issues.append(
                ValidationIssue(
                    code="excessive_control_characters",
                    message=(
                        "Non-printable control-character ratio "
                        f"{control_char_ratio:.2%} exceeds the configured maximum "
                        f"{self.max_control_char_ratio:.2%}."
                    ),
                )
            )

        return ValidationResult(
            is_valid=not issues,
            issues=tuple(issues),
            content_length=content_length,
            control_char_count=control_char_count,
            control_char_ratio=control_char_ratio,
        )

    @staticmethod
    def _is_disallowed_character(character: str) -> bool:
        return (
            not character.isprintable()
            and character not in _ALLOWED_NON_PRINTABLE_CHARACTERS
        )

    @staticmethod
    def _validate_configuration(
        *,
        min_content_length: int,
        max_control_char_ratio: float,
    ) -> None:
        if isinstance(min_content_length, bool) or not isinstance(
            min_content_length, int
        ):
            raise TypeError("min_content_length must be an integer.")
        if min_content_length < 0:
            raise ValueError("min_content_length must not be negative.")
        if isinstance(max_control_char_ratio, bool) or not isinstance(
            max_control_char_ratio, (int, float)
        ):
            raise TypeError("max_control_char_ratio must be a number.")
        if not 0.0 <= max_control_char_ratio <= 1.0:
            raise ValueError("max_control_char_ratio must be between 0.0 and 1.0.")

