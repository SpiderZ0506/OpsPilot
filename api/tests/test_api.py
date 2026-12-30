"""FastAPI / SSE 自检；使用 FakeAgent，不调用真实模型。

运行：
    python -m api.tests.test_api
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from agent.memory import ConversationStore
from utils.trace_context import get_trace_context


TOKEN_A = "a" * 43
TOKEN_B = "b" * 43
HEADERS_A = {"Authorization": f"Bearer {TOKEN_A}"}
HEADERS_B = {"Authorization": f"Bearer {TOKEN_B}"}


class FakeAgent:
    """只产出固定事件，避免自检依赖 DeepSeek / reranker。"""

    def __init__(self):
        self.calls = []

    def execute_stream_events(self, query, thread_id=None, **kwargs):
        self.calls.append({
            "query": query,
            "thread_id": thread_id,
            "context": get_trace_context(),
            **kwargs,
        })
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
    response = client.post(
        "/chat",
        json={
            "message": "hello",
            "user_id": "attacker",
            "metadata": {"user_id": "attacker"},
        },
    )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]

    events = parse_sse(response.text)
    for event_name in ("meta", "route", "token", "tool_start", "tool_end", "final", "done"):
        assert event_name in events, event_name

    assert events["final"][-1]["content"] == "hello world"
    assert events["meta"][0]["user_id"] == "user-a"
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


def test_auth_and_conversation_isolation(client: TestClient) -> None:
    conversation_id = client.post(
        "/conversations", json={"title": "private"}
    ).json()["id"]
    with TestClient(
        client.app,
        headers=HEADERS_B,
    ) as other_user:
        assert other_user.get("/conversations").json() == []
        assert other_user.get(f"/conversations/{conversation_id}").status_code == 404
        assert other_user.patch(
            f"/conversations/{conversation_id}", json={"title": "stolen"}
        ).status_code == 404
        assert other_user.post(
            "/chat",
            json={"message": "hi", "conversation_id": conversation_id},
        ).status_code == 404

    with TestClient(client.app) as anonymous:
        assert anonymous.get("/conversations").status_code == 401
        assert anonymous.post("/chat", json={"message": "hi"}).status_code == 401

    assert client.get(f"/conversations/{conversation_id}").status_code == 200


def test_authentication_required(client: TestClient) -> None:
    # Every protected route must reject missing/malformed/unknown credentials.
    endpoints = [
        ("GET", "/conversations", None),
        ("POST", "/conversations", {"title": "denied"}),
        ("GET", "/conversations/missing", None),
        ("PATCH", "/conversations/missing", {"title": "denied"}),
        ("POST", "/chat", {"message": "denied"}),
    ]
    for credential in ("", "Basic abc", "Bearer", "Bearer wrong-token"):
        for method, path, body in endpoints:
            response = client.request(
                method, path, json=body, headers={"Authorization": credential}
            )
            assert response.status_code == 401, (method, path, response.text)
            assert response.headers["www-authenticate"] == "Bearer"


def test_auth_configuration_fails_closed(client: TestClient) -> None:
    invalid_configs = [
        None, "", "invalid-json", "{}", "[]", "null",
        json.dumps({TOKEN_A: ""}),
        json.dumps({"short": "user-a"}),
        json.dumps({TOKEN_A: "user-a", TOKEN_B: 12}),
    ]
    for configuration in invalid_configs:
        with patch.dict(os.environ):
            if configuration is None:
                os.environ.pop("API_BEARER_TOKENS", None)
            else:
                os.environ["API_BEARER_TOKENS"] = configuration
            with patch("api.service.get_store", side_effect=AssertionError("DB accessed")):
                assert client.get("/conversations").status_code == 503
                assert client.post("/chat", json={"message": "denied"}).status_code == 503
                assert client.get("/health", headers={"Authorization": ""}).status_code == 200
                with TestClient(client.app) as anonymous:
                    assert anonymous.get("/conversations").status_code == 503


def test_identity_and_memory_scope(client: TestClient, fake: FakeAgent) -> None:
    first = parse_sse(client.post("/chat", json={"message": "first"}).text)
    conversation_id = first["meta"][0]["conversation_id"]
    initial_calls = len(fake.calls)
    before = client.get(f"/conversations/{conversation_id}").json()

    # A body user_id or forged metadata never grants access to another owner.
    denied = client.post(
        "/chat", headers=HEADERS_B,
        json={"message": "stolen", "conversation_id": conversation_id, "user_id": "user-a"},
    )
    missing = client.post(
        "/chat", headers=HEADERS_B,
        json={"message": "stolen", "conversation_id": "missing"},
    )
    assert denied.status_code == missing.status_code == 404
    assert denied.json() == missing.json()
    assert len(fake.calls) == initial_calls
    assert client.get(f"/conversations/{conversation_id}").json() == before

    resumed = client.post(
        "/chat", json={
            "message": "follow up", "conversation_id": conversation_id,
            "user_id": "user-b",
            "metadata": {
                "user_id": "user-b", "thread_id": "forged",
                "conversation_id": "forged", "trace_id": "forged", "entrypoint": "forged",
            },
        },
    )
    assert resumed.status_code == 200
    meta = parse_sse(resumed.text)["meta"][0]
    call = fake.calls[-1]
    assert meta["conversation_id"] == conversation_id
    assert meta["user_id"] == call["user_id"] == call["context"]["user_id"] == "user-a"
    assert call["thread_id"] == call["metadata"]["thread_id"] == conversation_id
    assert call["metadata"]["conversation_id"] == conversation_id
    assert call["metadata"]["trace_id"] == meta["trace_id"]
    assert call["metadata"]["entrypoint"] == "api"
    detail = client.get(f"/conversations/{conversation_id}").json()
    assert len(detail["messages"]) == 4

    other = client.post("/chat", headers=HEADERS_B, json={"message": "own message"})
    other_id = parse_sse(other.text)["meta"][0]["conversation_id"]
    assert fake.calls[-1]["thread_id"] == other_id != conversation_id
    assert fake.calls[-1]["user_id"] == "user-b"
    assert client.get(f"/conversations/{other_id}").status_code == 404
    assert conversation_id not in [
        row["id"] for row in client.get("/conversations", headers=HEADERS_B).json()
    ]


def test_legacy_sessions_stay_local(client: TestClient, store: ConversationStore) -> None:
    store.create_with_first_message("legacy-local", "Old session", "private local text")
    assert store.get_conversation("legacy-local") is not None
    for headers in (HEADERS_A, HEADERS_B):
        assert "legacy-local" not in [
            row["id"] for row in client.get("/conversations", headers=headers).json()
        ]
        assert client.get("/conversations/legacy-local", headers=headers).status_code == 404
        assert client.patch(
            "/conversations/legacy-local", headers=headers, json={"title": "stolen"}
        ).status_code == 404
        assert client.post(
            "/chat", headers=headers,
            json={"message": "stolen", "conversation_id": "legacy-local"},
        ).status_code == 404
    assert [row["id"] for row in store.list_conversations()] == ["legacy-local"]


def test_token_rotation_preserves_owner(client: TestClient) -> None:
    conversation_id = client.post("/conversations", json={"title": "rotation"}).json()["id"]
    new_token = "new-" + "c" * 43
    with patch.dict(os.environ, {"API_BEARER_TOKENS": json.dumps({new_token: "user-a"})}):
        assert client.get(f"/conversations/{conversation_id}").status_code == 401
        response = client.get(
            f"/conversations/{conversation_id}",
            headers={"Authorization": f"Bearer {new_token}"},
        )
        assert response.status_code == 200


def test_cors_and_openapi(client: TestClient) -> None:
    allowed = client.options("/chat", headers={
        "Origin": "http://localhost:3000",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type",
    })
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    denied = client.options("/chat", headers={
        "Origin": "https://untrusted.example",
        "Access-Control-Request-Method": "POST",
    })
    assert "access-control-allow-origin" not in denied.headers
    schema = client.get("/openapi.json").json()
    assert schema["paths"]["/chat"]["post"]["security"] == [{"HTTPBearer": []}]


def main() -> None:
    import api.service as service

    original_get_store = service.get_store
    original_get_agent = service.get_agent
    original_tokens = os.environ.get("API_BEARER_TOKENS")
    os.environ["API_BEARER_TOKENS"] = json.dumps(
        {TOKEN_A: "user-a", TOKEN_B: "user-b"}
    )
    original_cors = os.environ.get("API_CORS_ORIGINS")
    os.environ["API_CORS_ORIGINS"] = "http://localhost:3000"

    with tempfile.TemporaryDirectory() as tmp:
        store = ConversationStore(str(Path(tmp) / "api_test.db"))
        fake = FakeAgent()
        service.get_store = lambda: store
        service.get_agent = lambda: fake

        try:
            from api.main import app

            # Flushing real tracing clients is unrelated to auth tests; no network.
            with patch("api.main.flush_traces"), patch("api.service.close_singletons"), TestClient(
                app,
                headers=HEADERS_A,
            ) as client:
                test_health(client)
                print("OK test_health")
                test_conversation_crud(client)
                print("OK test_conversation_crud")
                test_chat_sse(client)
                print("OK test_chat_sse")
                test_missing_conversation(client)
                print("OK test_missing_conversation")
                test_auth_and_conversation_isolation(client)
                print("OK test_auth_and_conversation_isolation")
                test_authentication_required(client)
                print("OK test_authentication_required")
                test_auth_configuration_fails_closed(client)
                print("OK test_auth_configuration_fails_closed")
                test_identity_and_memory_scope(client, fake)
                print("OK test_identity_and_memory_scope")
                test_legacy_sessions_stay_local(client, store)
                print("OK test_legacy_sessions_stay_local")
                test_token_rotation_preserves_owner(client)
                print("OK test_token_rotation_preserves_owner")
                test_cors_and_openapi(client)
                print("OK test_cors_and_openapi")
        finally:
            service.get_store = original_get_store
            service.get_agent = original_get_agent
            store.close()
            if original_tokens is None:
                os.environ.pop("API_BEARER_TOKENS", None)
            else:
                os.environ["API_BEARER_TOKENS"] = original_tokens
            if original_cors is None:
                os.environ.pop("API_CORS_ORIGINS", None)
            else:
                os.environ["API_CORS_ORIGINS"] = original_cors

    print("\n11 个 FastAPI 自检全部通过")


if __name__ == "__main__":
    main()
