"""Lightweight preprocessing for Documents before embedding."""

from langchain_core.documents import Document

from rag.preprocessing.cleaner import (
    DocumentCleaner,
    clean_document,
    clean_documents,
)
from rag.preprocessing.models import (
    PreprocessingResult,
    RejectedDocument,
    ValidationIssue,
    ValidationResult,
)
from rag.preprocessing.validator import (
    DEFAULT_MAX_CONTROL_CHAR_RATIO,
    DEFAULT_MIN_CONTENT_LENGTH,
    DocumentValidator,
)


def preprocess_documents(
    documents: list[Document],
    min_content_length: int = DEFAULT_MIN_CONTENT_LENGTH,
    max_control_char_ratio: float = DEFAULT_MAX_CONTROL_CHAR_RATIO,
) -> PreprocessingResult:
    """Clean first, then validate every Document without aborting the batch."""

    cleaner = DocumentCleaner()
    validator = DocumentValidator(
        min_content_length=min_content_length,
        max_control_char_ratio=max_control_char_ratio,
    )
    accepted_documents: list[Document] = []
    rejected_documents: list[RejectedDocument] = []

    for source_document in documents:
        cleaned_document = cleaner.clean(source_document)
        validation = validator.validate(cleaned_document)

        if validation.is_valid:
            accepted_documents.append(cleaned_document)
        else:
            rejected_documents.append(
                RejectedDocument(
                    document=cleaned_document,
                    reasons=validation.reasons,
                    validation=validation,
                )
            )

    return PreprocessingResult(
        accepted_documents=accepted_documents,
        rejected_documents=rejected_documents,
    )


__all__ = [
    "DEFAULT_MAX_CONTROL_CHAR_RATIO",
    "DEFAULT_MIN_CONTENT_LENGTH",
    "DocumentCleaner",
    "DocumentValidator",
    "PreprocessingResult",
    "RejectedDocument",
    "ValidationIssue",
    "ValidationResult",
    "clean_document",
    "clean_documents",
    "preprocess_documents",
]

