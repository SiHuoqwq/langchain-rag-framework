"""Structured results for document validation and batch preprocessing."""

from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """One machine-readable and human-readable validation failure."""

    code: str
    message: str


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Detailed quality validation outcome for one Document."""

    is_valid: bool
    issues: tuple[ValidationIssue, ...]
    content_length: int
    control_char_count: int
    control_char_ratio: float

    @property
    def reasons(self) -> list[str]:
        """Return a fresh list of human-readable failure reasons."""

        return [issue.message for issue in self.issues]


@dataclass(slots=True)
class RejectedDocument:
    """A cleaned Document and the reasons it failed validation."""

    document: Document
    reasons: list[str]
    validation: ValidationResult


@dataclass(slots=True)
class PreprocessingResult:
    """Batch result separating accepted and rejected Documents."""

    accepted_documents: list[Document]
    rejected_documents: list[RejectedDocument]

