"""HTTP-level contract for the browser fullstack fake server."""

import json
import unittest

from fastapi.testclient import TestClient

from tests.e2e.fake_fullstack_api import app, reset_state


class FakeFullstackApiTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_state()

    def test_empty_upload_stream_and_delete_flow(self) -> None:
        with TestClient(app) as client:
            empty = client.get("/api/documents")
            uploaded = client.post(
                "/api/documents/upload",
                files={
                    "file": (
                        "browser-guide.md",
                        "# 浏览器联调\n这是一个确定性的本地测试文档。".encode(
                            "utf-8"
                        ),
                        "text/markdown",
                    )
                },
            )
            listed = client.get("/api/documents")
            streamed = client.post(
                "/api/chat/stream",
                json={
                    "question": "这个文档说明什么？",
                    "history": [],
                },
            )
            deleted = client.delete(
                "/api/documents/uploads%2Fbrowser-guide.md"
            )
            final = client.get("/api/documents")

        self.assertEqual(empty.json(), {"documents": [], "count": 0})
        self.assertEqual(uploaded.status_code, 201)
        self.assertEqual(
            uploaded.json()["document"]["original_filename"],
            "browser-guide.md",
        )
        self.assertEqual(listed.json()["count"], 1)
        events = parse_sse(streamed.text)
        self.assertEqual(
            [event["event"] for event in events],
            ["status", "token", "token", "sources", "done"],
        )
        self.assertEqual(
            events[-2]["data"]["sources"][0]["filename"],
            "browser-guide.md",
        )
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(final.json(), {"documents": [], "count": 0})


def parse_sse(body: str) -> list[dict]:
    events: list[dict] = []
    for block in body.strip().split("\n\n"):
        values = {}
        for line in block.splitlines():
            name, value = line.split(":", 1)
            values[name] = value.lstrip()
        events.append(
            {
                "event": values["event"],
                "data": json.loads(values["data"]),
            }
        )
    return events


if __name__ == "__main__":
    unittest.main()
