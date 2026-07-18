"""Shared interface and metadata normalization for document loaders."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document


class BaseDocumentLoader(BaseLoader, ABC):
    """Base class for file loaders that return normalized Documents."""

    supported_extensions: ClassVar[frozenset[str]]
    file_type: ClassVar[str]

    def __init__(self, file_path: str | Path) -> None:
        self.file_path = Path(file_path).expanduser().resolve()
        self._validate_file()

    def lazy_load(self) -> Iterator[Document]:
        """Yield Documents while preserving and extending loader metadata."""

        source = str(self.file_path)
        for document in self._create_langchain_loader().lazy_load():
            # 保留页码等原始 Metadata（元数据），再统一补充来源和文件类型。
            document.metadata = {
                **document.metadata,
                "source": source,
                "file_type": self.file_type,
            }
            yield document

    @abstractmethod
    def _create_langchain_loader(self) -> BaseLoader:
        """Create the format-specific LangChain loader."""

    def _validate_file(self) -> None:
        if not self.file_path.exists():
            raise FileNotFoundError(f"Document does not exist: {self.file_path}")
        if not self.file_path.is_file():
            raise ValueError(f"Document path is not a file: {self.file_path}")
        if self.file_path.suffix.lower() not in self.supported_extensions:
            raise ValueError(
                f"{self.__class__.__name__} does not support "
                f"the extension '{self.file_path.suffix}'."
            )

