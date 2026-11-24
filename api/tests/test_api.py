"""FastAPI / SSE 自检；使用 FakeAgent，不调用真实模型。

运行：
    python -m api.tests.test_api
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from agent.memory import ConversationStore


class FakeAgent:
    """只产出固定事件，避免自检依赖 DeepSeek / reranker。"""

    def execute_stream_events(self, query, thread_id=None, **kwargs):
        yield {
            "type": "route",
            "intent": "knowledge_qa",
            "action": "answer",
            "confidence": 0.9,
            "service_name": None,
            "time_range": None,
            "missing_slots": [],
        }
        yield {"type": "token", "content": "hello "}
        yield {"type": "token", "content": "world"}
        yield {
            "type": "tool_start",
            "name": "rag_summarize",
            "args": {"query": query},
        }
        yield {"type": "tool_end", "name": "rag_summarize", "ok": True}
        yield {"type": "final", "content": "hello world"}

    def close(self) -> None:
        pass


def parse_sse(text: str) -> dict[str, list[dict]]:
    events: dict[str, list[dict]] = {}
    for block in text.split("\n\n"):
        lines = [line for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        name = None
        data = None
        for line in lines:
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                data = line[len("data: "):]
        if name:
            events.setdefault(name, []).append(json.loads(data) if data else {})
    return events


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_conversation_crud(client: TestClient) -> None:
    response = client.post("/conversations", json={"title": "Test"})
    assert response.status_code == 201
    conversation_id = response.json()["id"]

    conversations = client.get("/conversations").json()
    assert any(item["id"] == conversation_id for item in conversations)

    response = client.patch(
        f"/conversations/{conversation_id}",
        json={"title": "Renamed"},
    )
    assert response.status_code == 200
    assert response.json()["title"] == "Renamed"

    detail = client.get(f"/conversations/{conversation_id}").json()
    assert detail["title"] == "Renamed"
    assert detail["messages"] == []
    assert client.get("/conversations/missing").status_code == 404


def test_chat_sse(client: TestClient) -> None:
    response = client.post("/chat", json={"message": "hello"})
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]

    events = parse_sse(response.text)
    for event_name in ("meta", "route", "token", "tool_start", "tool_end", "final", "done"):
        assert event_name in events, event_name

    assert events["final"][-1]["content"] == "hello world"
    conversation_id = events["meta"][0]["conversation_id"]

    detail = client.get(f"/conversations/{conversation_id}").json()
    assert [message["role"] for message in detail["messages"]] == [
        "user",
        "assistant",
    ]
    assert detail["messages"][0]["content"] == "hello"
    assert detail["messages"][1]["content"] == "hello world"


def test_missing_conversation(client: TestClient) -> None:
    response = client.post(
        "/chat",
        json={"message": "hi", "conversation_id": "missing"},
    )
    assert response.status_code == 404


def main() -> None:
    import api.service as service

    original_get_store = service.get_store
    original_get_agent = service.get_agent

    with tempfile.TemporaryDirectory() as tmp:
        store = ConversationStore(str(Path(tmp) / "api_test.db"))
        service.get_store = lambda: store
        service.get_agent = lambda: FakeAgent()

        try:
            from api.main import app

            with TestClient(app) as client:
                test_health(client)
                print("OK test_health")
                test_conversation_crud(client)
                print("OK test_conversation_crud")
                test_chat_sse(client)
                print("OK test_chat_sse")
                test_missing_conversation(client)
                print("OK test_missing_conversation")
        finally:
            service.get_store = original_get_store
            service.get_agent = original_get_agent
            store.close()

    print("\n4 个 FastAPI 自检全部通过")


if __name__ == "__main__":
    main()
