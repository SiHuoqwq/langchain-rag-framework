"""Small deterministic RAG evaluation without external models or API calls."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from langchain_core.embeddings import Embeddings  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

from rag.config.settings import (  # noqa: E402
    RagSettings,
    RetrieverSettings,
    TextSplitterSettings,
    VectorStoreSettings,
)
from rag.retrievers import create_retriever  # noqa: E402
from rag.services import IngestionService, QueryService  # noqa: E402
from rag.vectorstores import create_chroma_store  # noqa: E402


class EvaluationEmbeddings(Embeddings):
    model_name = "evaluation-deterministic-embedding"

    class _Client:
        max_seq_length = 4096

        class _Tokenizer:
            def __call__(self, text: str, **kwargs) -> dict[str, list[int]]:
                del kwargs
                return {"input_ids": list(range(len(text) + 2))}

        tokenizer = _Tokenizer()

    client = _Client()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    @classmethod
    def _embed(cls, text: str) -> list[float]:
        normalized = text.casefold()
        terms = (
            ("python", (0,)),
            ("编程语言", (0,)),
            ("软件开发", (0,)),
            ("rag", (1,)),
            ("检索", (1,)),
            ("retrieval", (1,)),
            ("向量", (1,)),
            ("java", (2,)),
            ("企业应用", (2,)),
            ("果树", (3,)),
            ("土壤", (3,)),
            ("api key", (4,)),
            ("密钥", (4,)),
            ("撤销", (4,)),
        )
        vector = [0.0] * 6
        for term, indexes in terms:
            if term in normalized:
                for index in indexes:
                    vector[index] += 1.0
        if not any(vector):
            vector[5] = 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector]


CORPUS = {
    "eval/python.txt": "Python 是一种编程语言，可用于软件开发。",
    "eval/rag.txt": "RAG 先检索知识，再使用向量和上下文生成回答。 Retrieval connects a query to relevant context.",
    "eval/java.txt": "Java 是一种面向对象的编程语言，常用于企业应用。",
    "eval/fruit.txt": "果树种植需要关注土壤、水分和光照。",
    "eval/security.txt": "API Key 是敏感密钥；泄露后应立即撤销并重新配置。",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "tests" / "fixtures" / "evaluation_dataset.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        dataset = _load_dataset(args.dataset)
        metrics = _evaluate(dataset)
        print("Evaluation Dataset: deterministic local fixture")
        print(f"Cases: {len(dataset)}")
        for name, metric in metrics.items():
            print(metric.format_line(name))
        print(
            "Note: Keyword Coverage measures expected keyword presence, "
            "not complete answer correctness."
        )
        return 0
    except Exception as exc:
        print(f"[FAIL] evaluation: {type(exc).__name__}")
        return 1


def _load_dataset(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) < 10:
        raise ValueError("Evaluation dataset must contain at least 10 cases.")
    required = {
        "question",
        "expected_document_key",
        "expected_keywords",
        "should_refuse",
    }
    for index, item in enumerate(data):
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError(f"Evaluation case {index} has an invalid schema.")
    return data


@dataclass(frozen=True)
class MetricResult:
    """A metric with explicit numerator/denominator semantics."""

    numerator: float
    denominator: int

    @property
    def decimal_value(self) -> float | None:
        """Return None for an inapplicable metric instead of inventing zero."""

        if self.denominator == 0:
            return None
        return self.numerator / self.denominator

    def format_line(self, name: str) -> str:
        if self.decimal_value is None:
            return f"{name}: {self._format_number(self.numerator)}/{self.denominator} = N/A"
        return (
            f"{name}: {self._format_number(self.numerator)}/{self.denominator} = "
            f"{self.decimal_value:.3f}"
        )

    @staticmethod
    def _format_number(value: float) -> str:
        numeric = float(value)
        return str(int(numeric)) if numeric.is_integer() else f"{numeric:.3f}"


@dataclass(frozen=True)
class EvaluationOutcome:
    """The observable result for one evaluation case."""

    should_refuse: bool
    refused: bool
    first_rank_hit: bool = False
    top_k_hit: bool = False
    source_hit: bool = False
    keyword_coverage: float = 0.0


def calculate_metrics(outcomes: Iterable[EvaluationOutcome]) -> dict[str, MetricResult]:
    """Calculate metrics without running a model, including empty-set handling.

    Retrieval and answer metrics use only answerable cases. Refusal Accuracy is
    the true-positive rate over refusal cases. Decision Accuracy uses all cases.
    """

    cases = list(outcomes)
    answerable = [item for item in cases if not item.should_refuse]
    refusal_cases = [item for item in cases if item.should_refuse]
    return {
        "Retrieval Hit Rate": MetricResult(
            sum(item.first_rank_hit for item in answerable), len(answerable)
        ),
        "Top-K Hit Rate": MetricResult(
            sum(item.top_k_hit for item in answerable), len(answerable)
        ),
        "Refusal Accuracy": MetricResult(
            sum(item.refused for item in refusal_cases), len(refusal_cases)
        ),
        "Decision Accuracy": MetricResult(
            sum(item.refused == item.should_refuse for item in cases), len(cases)
        ),
        "Source Accuracy": MetricResult(
            sum(item.source_hit for item in answerable), len(answerable)
        ),
        "Keyword Coverage": MetricResult(
            sum(item.keyword_coverage for item in answerable), len(answerable)
        ),
    }


def _evaluate(dataset: list[dict[str, Any]]) -> dict[str, MetricResult]:
    embedding = EvaluationEmbeddings()
    preferred_parent = Path("D:/Codex/Temp")
    temporary_parent = preferred_parent if preferred_parent.is_dir() else None
    with tempfile.TemporaryDirectory(dir=temporary_parent) as directory, tempfile.TemporaryDirectory(dir=temporary_parent) as files:
        files_root = Path(files)
        for document_key, content in CORPUS.items():
            path = files_root / Path(document_key).name
            path.write_text(content, encoding="utf-8")

        vector_settings = VectorStoreSettings(
            EMBEDDING_PROVIDER="fake",
            EMBEDDING_MODEL_NAME=embedding.model_name,
            CHROMA_PERSIST_DIRECTORY=directory,
            CHROMA_COLLECTION_NAME="evaluation",
            _env_file=None,
        )
        store = create_chroma_store(embedding, vector_settings)
        try:
            ingestion = IngestionService(
                embedding_model=embedding,
                vector_store=store,
                settings=TextSplitterSettings(_env_file=None),
            )
            for document_key in CORPUS:
                ingestion.ingest_file(
                    files_root / Path(document_key).name,
                    document_key=document_key,
                )
            retriever = create_retriever(
                store,
                RetrieverSettings(
                    RETRIEVER_SEARCH_TYPE="similarity",
                    RETRIEVER_TOP_K=2,
                    RETRIEVER_MAX_DISTANCE=0.35,
                    _env_file=None,
                ),
            )
            llm = RunnableLambda(
                lambda prompt: AIMessage(
                    content=f"Deterministic answer from context: {prompt}"
                )
            )
            service = QueryService(
                retriever=retriever,
                llm=llm,
                settings=RagSettings(_env_file=None),
            )

            outcomes: list[EvaluationOutcome] = []
            for case in dataset:
                result = service.ask(case["question"])
                expected_key = case["expected_document_key"]
                should_refuse = bool(case["should_refuse"])
                if should_refuse:
                    outcomes.append(
                        EvaluationOutcome(
                            should_refuse=True,
                            refused=result.refused_due_to_no_context,
                        )
                    )
                    continue

                retrieved_keys = [
                    document.metadata.get("document_key")
                    for document in result.retrieved_documents
                ]
                source_keys = [source.document_key for source in result.sources]
                answer_lower = result.answer.casefold()
                keywords = [str(keyword).casefold() for keyword in case["expected_keywords"]]
                coverage = (
                    sum(keyword in answer_lower for keyword in keywords) / len(keywords)
                    if keywords
                    else 1.0
                )
                outcomes.append(
                    EvaluationOutcome(
                        should_refuse=False,
                        refused=result.refused_due_to_no_context,
                        first_rank_hit=bool(retrieved_keys and retrieved_keys[0] == expected_key),
                        top_k_hit=expected_key in retrieved_keys,
                        source_hit=expected_key in source_keys,
                        keyword_coverage=coverage,
                    )
                )

            return calculate_metrics(outcomes)
        finally:
            store.close()


if __name__ == "__main__":
    raise SystemExit(main())
