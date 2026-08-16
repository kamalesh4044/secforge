"""OpenAI-compatible HTTP server for a SecForge model.

Exposes `/v1/models` and `/v1/chat/completions` (streaming and non-streaming)
so any OpenAI-compatible client — including the ai-toolkit CLIs via
`OPENAI_BASE_URL` — can talk to the tuned model.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any, Literal, Protocol

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

APP_ID_PREFIX = "chatcmpl"


class ModelRuntime(Protocol):
    model_id: str

    def ensure_loaded(self) -> None: ...

    def generate(
        self,
        messages: list[dict[str, object]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str]: ...


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="secforge", description="Ignored; the served model is used.")
    messages: list[ChatMessage]
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    stream: bool = False


def create_app(runtime: ModelRuntime) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        runtime.ensure_loaded()
        yield

    app = FastAPI(title="SecForge", version="0.1.0", lifespan=lifespan)

    @app.get("/v1/models")
    def list_models() -> JSONResponse:
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": runtime.model_id,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "secforge",
                    }
                ],
            }
        )

    @app.post("/v1/chat/completions", response_model=None)
    def chat_completions(body: ChatCompletionRequest) -> JSONResponse | StreamingResponse:
        messages: list[dict[str, Any]] = [m.model_dump() for m in body.messages]
        if body.stream:
            return StreamingResponse(
                _stream_events(runtime, messages, body),
                media_type="text/event-stream",
            )
        text = "".join(runtime.generate(messages, temperature=body.temperature, max_tokens=body.max_tokens))
        return JSONResponse(_completion_object(runtime.model_id, text, messages))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


def _stream_events(
    runtime: ModelRuntime,
    messages: list[dict[str, Any]],
    body: ChatCompletionRequest,
) -> Iterator[str]:
    completion_id = f"{APP_ID_PREFIX}-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    yield _sse({"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})

    for chunk in runtime.generate(messages, temperature=body.temperature, max_tokens=body.max_tokens):
        yield _sse(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": runtime.model_id,
                "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
            }
        )

    yield _sse(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": runtime.model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    )
    yield "data: [DONE]\n\n"


def _completion_object(model_id: str, text: str, messages: list[dict[str, Any]]) -> dict[str, object]:
    prompt_tokens = _rough_tokens(messages)
    completion_tokens = _rough_tokens(text)
    return {
        "id": f"{APP_ID_PREFIX}-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _rough_tokens(text: str | list[dict[str, Any]]) -> int:
    if isinstance(text, list):
        text = " ".join(str(m.get("content", "")) for m in text)
    return max(1, len(text.split()))


def _sse(payload: dict[str, object]) -> str:
    import json

    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
