"""Network-free tests for QueryService dependency and lifecycle behavior."""

import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag.chains import NO_CONTEXT_ANSWER
from rag.chains.models import RagResult
from rag.services import QueryService, QueryServiceError


def result_for(question: str = "问题") -> RagResult:
    return RagResult(
        question=question,
        answer="答案",
        sources=[],
        retrieved_documents=[],
        used_documents=[],
        retrieval_count=0,
        refused_due_to_no_context=True,
    )


class FakeChain:
    def __init__(self, result: RagResult | None = None) -> None:
        self.result = result or result_for()
        self.calls: list[object] = []
        self.error: Exception | None = None

    def invoke(self, question: object):
        self.calls.append(question)
        if self.error is not None:
            raise self.error
        return self.result


class QueryServiceTests(unittest.TestCase):
    def test_injected_chain_is_reused_and_returns_rag_result(self) -> None:
        chain = FakeChain(result_for("Python 问题"))
        service = QueryService(rag_chain=chain)

        first = service.ask("Python 问题")
        second = service.ask("第二个问题")

        self.assertEqual(first.question, "Python 问题")
        self.assertEqual(second.question, "Python 问题")
        self.assertEqual(
            chain.calls,
            [
                {
                    "question": "Python 问题",
                    "retrieval_question": "Python 问题",
                    "contextualization_used": False,
                },
                {
                    "question": "第二个问题",
                    "retrieval_question": "第二个问题",
                    "contextualization_used": False,
                },
            ],
        )

    def test_retriever_and_llm_create_chain_once(self) -> None:
        fake_chain = FakeChain()
        with patch(
            "rag.services.query_service.create_rag_chain",
            return_value=fake_chain,
        ) as create_chain:
            service = QueryService(
                retriever=object(),
                llm=RunnableLambda(
                    lambda prompt: AIMessage(content="standalone")
                ),
            )
            service.ask("问题一")
            service.ask("问题二")

        create_chain.assert_called_once()
        self.assertEqual(len(fake_chain.calls), 2)

    def test_no_context_refusal_is_preserved_without_changing_question(self) -> None:
        original_question = "  没有答案的问题？  "
        no_context_result = RagResult(
            question=original_question,
            answer=NO_CONTEXT_ANSWER,
            sources=[],
            retrieved_documents=[],
            used_documents=[],
            retrieval_count=0,
            refused_due_to_no_context=True,
        )
        chain = FakeChain(no_context_result)

        result = QueryService(rag_chain=chain).ask(original_question)

        self.assertEqual(
            chain.calls,
            [
                {
                    "question": original_question.strip(),
                    "retrieval_question": original_question.strip(),
                    "contextualization_used": False,
                }
            ],
        )
        self.assertEqual(result.answer, NO_CONTEXT_ANSWER)
        self.assertTrue(result.refused_due_to_no_context)

    def test_empty_question_rejected_before_chain_and_errors_preserve_cause(self) -> None:
        chain = FakeChain()
        service = QueryService(rag_chain=chain)
        for question in ("", "   ", "\n"):
            with self.subTest(question=question):
                with self.assertRaises(ValueError):
                    service.ask(question)
        self.assertEqual(chain.calls, [])

        chain.error = RuntimeError("LLM failed")
        with self.assertRaises(QueryServiceError) as context:
            service.ask("valid")
        self.assertIsInstance(context.exception.__cause__, RuntimeError)

    def test_invalid_dependencies_and_unexpected_result_fail_fast(self) -> None:
        with self.assertRaises(ValueError):
            QueryService()
        with self.assertRaises(ValueError):
            QueryService(rag_chain=FakeChain(), retriever=object())

        class BadChain:
            def invoke(self, question: str):
                return "not a RagResult"

        with self.assertRaises(QueryServiceError):
            QueryService(rag_chain=BadChain()).ask("问题")

    @patch("rag.embeddings.create_embedding_model")
    @patch("rag.vectorstores.create_chroma_store")
    def test_query_service_does_not_create_embedding_or_chroma(
        self,
        chroma_factory,
        embedding_factory,
    ) -> None:
        service = QueryService(rag_chain=FakeChain())
        service.ask("问题")
        chroma_factory.assert_not_called()
        embedding_factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
