from __future__ import annotations

from collections.abc import Iterator

from fastapi.testclient import TestClient

from secforge.serve.app import create_app


class FakeRuntime:
    model_id = "fake/secforge"

    def __init__(self) -> None:
        self.loaded = False

    def ensure_loaded(self) -> None:
        self.loaded = True

    def generate(
        self,
        messages: list[dict],
        *,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str]:
        yield from ("hel", "lo ", "world")


def make_client() -> tuple[TestClient, FakeRuntime]:
    runtime = FakeRuntime()
    return TestClient(create_app(runtime)), runtime


def test_health() -> None:
    client, _ = make_client()
    with client:
        assert client.get("/health").json() == {"status": "ok"}


def test_list_models() -> None:
    client, runtime = make_client()
    with client:
        response = client.get("/v1/models")
        assert response.status_code == 200
        body = response.json()
        assert body["object"] == "list"
        assert body["data"][0]["id"] == runtime.model_id


def test_chat_completion_non_streaming() -> None:
    client, runtime = make_client()
    with client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "hello world"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["total_tokens"] >= 1
    assert runtime.loaded


def test_chat_completion_streaming() -> None:
    client, _ = make_client()
    with client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    body = response.text
    assert "data:" in body
    assert '"content": "hel"' in body
    assert '"content": "world"' in body
    assert "[DONE]" in body


def test_chat_completion_validates_unknown_role() -> None:
    client, _ = make_client()
    with client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "admin", "content": "hi"}]},
        )
    assert response.status_code == 422


def test_chat_completion_requires_messages() -> None:
    client, _ = make_client()
    with client:
        response = client.post("/v1/chat/completions", json={})
    assert response.status_code == 422
