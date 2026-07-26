"""Tests for native provider streaming through RagChain and QueryService."""

import unittest

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.runnables import RunnableLambda

from rag.chains import RagResult, RagStreamEvent, create_rag_chain
from rag.services import QueryService


class RecordingRetriever(RunnableLambda):
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.calls: list[str] = []
        super().__init__(self._retrieve)

    def _retrieve(self, question: str):
        self.calls.append(question)
        return list(self.documents)


class NativeStreamingLlm(RunnableLambda):
    def __init__(self, *, fail: Exception | None = None) -> None:
        self.invoke_calls = 0
        self.stream_calls = 0
        self.fail = fail
        super().__init__(self._invoke)

    def _invoke(self, prompt):
        self.invoke_calls += 1
        return AIMessage(content="non-streaming")

    def stream(self, prompt, config=None, **kwargs):
        del config, kwargs
        del prompt
        self.stream_calls += 1
        if self.fail is not None:
            raise self.fail
        yield AIMessageChunk(content="根据")
        yield AIMessageChunk(content=" [S1]。")


def knowledge_document() -> Document:
    return Document(
        page_content="用于回答问题的知识。",
        metadata={
            "source": "D:/private/guide.md",
            "document_key": "uploads/guide.md",
            "chunk_index": 0,
            "start_index": 12,
        },
    )


class StreamingQueryTests(unittest.TestCase):
    def test_stream_uses_native_llm_chunks_and_returns_final_rag_result(self) -> None:
        retriever = RecordingRetriever([knowledge_document()])
        llm = NativeStreamingLlm()
        service = QueryService(rag_chain=create_rag_chain(retriever, llm))

        events = list(service.stream("问题"))

        self.assertEqual(
            [event.content for event in events if event.type == "token"],
            ["根据", " [S1]。"],
        )
        done = events[-1]
        self.assertEqual(done.type, "done")
        self.assertIsInstance(done.result, RagResult)
        self.assertEqual(done.result.answer, "根据 [S1]。")
        self.assertEqual(done.result.sources[0].source_id, "S1")
        self.assertEqual(llm.stream_calls, 1)
        self.assertEqual(llm.invoke_calls, 0)

    def test_stream_refuses_without_calling_llm(self) -> None:
        llm = NativeStreamingLlm()
        service = QueryService(
            rag_chain=create_rag_chain(RecordingRetriever([]), llm)
        )

        events = list(service.stream("无关问题"))

        self.assertEqual(events, [RagStreamEvent(type="done", result=events[0].result)])
        self.assertTrue(events[0].result.refused_due_to_no_context)
        self.assertEqual(llm.stream_calls, 0)
        self.assertEqual(llm.invoke_calls, 0)

    def test_stream_propagates_provider_exception_for_api_mapping(self) -> None:
        service = QueryService(
            rag_chain=create_rag_chain(
                RecordingRetriever([knowledge_document()]),
                NativeStreamingLlm(fail=TimeoutError("secret provider detail")),
            )
        )

        with self.assertRaisesRegex(Exception, "RAG stream failed"):
            list(service.stream("问题"))


if __name__ == "__main__":
    unittest.main()
