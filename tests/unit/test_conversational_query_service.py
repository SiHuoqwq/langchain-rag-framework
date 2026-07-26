"""Tests for shared conversational behavior in ask and stream paths."""

import unittest

from langchain_core.messages import AIMessage

from rag.chains import RagResult, RagStreamEvent
from rag.conversations import (
    ConversationContextualizer,
    ConversationTurn,
)
from rag.services import QueryService


def refusal_result(question: str) -> RagResult:
    return RagResult(
        question=question,
        answer="知识库中没有足够信息回答这个问题。",
        sources=[],
        retrieved_documents=[],
        used_documents=[],
        retrieval_count=0,
        refused_due_to_no_context=True,
    )


class RecordingChain:
    def __init__(self) -> None:
        self.invoke_calls: list[object] = []
        self.stream_calls: list[object] = []

    def invoke(self, value: object) -> RagResult:
        self.invoke_calls.append(value)
        return refusal_result(value["question"])

    def stream_answer(self, value: object):
        self.stream_calls.append(value)
        yield RagStreamEvent(
            type="done",
            result=refusal_result(value["question"]),
        )


class RecordingRewriteLlm:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def invoke(self, prompt: object) -> AIMessage:
        self.calls.append(prompt)
        return AIMessage(
            content="RecursiveCharacterTextSplitter 有哪些限制？"
        )


def history() -> list[ConversationTurn]:
    return [
        ConversationTurn(
            role="user",
            content="项目使用哪种切分器？",
        ),
        ConversationTurn(
            role="assistant",
            content="使用 RecursiveCharacterTextSplitter。",
        ),
    ]


class ConversationalQueryServiceTests(unittest.TestCase):
    def test_ask_contextualizes_dependent_question_before_chain(self) -> None:
        chain = RecordingChain()
        rewrite_llm = RecordingRewriteLlm()
        service = QueryService(
            rag_chain=chain,
            contextualizer=ConversationContextualizer(llm=rewrite_llm),
        )

        result = service.ask("那它有什么限制？", history=history())

        self.assertTrue(result.refused_due_to_no_context)
        self.assertEqual(
            chain.invoke_calls,
            [
                {
                    "question": "那它有什么限制？",
                    "retrieval_question": (
                        "RecursiveCharacterTextSplitter 有哪些限制？"
                    ),
                    "contextualization_used": True,
                }
            ],
        )
        self.assertEqual(len(rewrite_llm.calls), 1)

    def test_stream_uses_same_contextualized_input_as_non_streaming(self) -> None:
        chain = RecordingChain()
        service = QueryService(
            rag_chain=chain,
            contextualizer=ConversationContextualizer(
                llm=RecordingRewriteLlm()
            ),
        )

        events = list(
            service.stream(
                "继续解释这个方案。",
                history=history(),
            )
        )

        self.assertEqual(events[-1].type, "done")
        self.assertEqual(
            chain.stream_calls,
            [
                {
                    "question": "继续解释这个方案。",
                    "retrieval_question": (
                        "RecursiveCharacterTextSplitter 有哪些限制？"
                    ),
                    "contextualization_used": True,
                }
            ],
        )

    def test_no_history_preserves_current_question(self) -> None:
        chain = RecordingChain()
        service = QueryService(rag_chain=chain)

        service.ask("当前项目使用什么 Embedding 模型？")

        self.assertEqual(
            chain.invoke_calls,
            [
                {
                    "question": "当前项目使用什么 Embedding 模型？",
                    "retrieval_question": "当前项目使用什么 Embedding 模型？",
                    "contextualization_used": False,
                }
            ],
        )

    def test_history_requires_conversation_turn_values(self) -> None:
        chain = RecordingChain()
        service = QueryService(rag_chain=chain)

        with self.assertRaises(TypeError):
            service.ask(
                "继续解释",
                history=[{"role": "user", "content": "上一轮"}],
            )

        self.assertEqual(chain.invoke_calls, [])


if __name__ == "__main__":
    unittest.main()
