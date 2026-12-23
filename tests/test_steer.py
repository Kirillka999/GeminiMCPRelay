import asyncio
import json
from unittest.mock import MagicMock

import httpx
import pytest
from google.genai import types

from gemini_mcp_relay.formatters import unsquash_contents
from gemini_mcp_relay.openai_orchestrator import stream_openai_chat_completions_loop
from gemini_mcp_relay.orchestrator import stream_generate_content_loop


class _FakeAdapter:
    def __init__(self, delay: float = 0.05, result=None, on_start=None, on_finish=None):
        self.delay = delay
        self.result = result or {"ok": True}
        self.on_start = on_start
        self.on_finish = on_finish
        self.calls = 0

    async def call_tool_raw(self, fc):
        self.calls += 1
        if self.on_start:
            self.on_start(fc)
        await asyncio.sleep(self.delay)
        if self.on_finish:
            self.on_finish(fc)
        return None, self.result


def test_unsquash_merges_consecutive_user_after_tool_response():
    """Steered history ends with [functionCall, functionResponse] followed by a user message."""
    fc_part = types.Part.from_function_call(name="search", args={"q": "x"})
    fr_part = types.Part.from_function_response(name="search", response={"items": [1]})
    squashed = [
        types.Content(role="user", parts=[types.Part.from_text(text="first")]),
        types.Content(role="model", parts=[fc_part, fr_part]),
        types.Content(role="user", parts=[types.Part.from_text(text="clarification")]),
    ]

    out = unsquash_contents(squashed)
    assert [c.role for c in out] == ["user", "model", "user"]
    assert out[2].parts[0].function_response.name == "search"
    assert out[2].parts[1].text == "clarification"


@pytest.mark.asyncio
async def test_gemini_stream_steer_finishes_tool_and_skips_next_turn():
    stop_event = asyncio.Event()
    events = []

    fc = types.FunctionCall(id="call_1", name="slow_tool", args={"k": 1})
    turn1_chunk = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                index=0,
                content=types.Content(
                    role="model",
                    parts=[types.Part(function_call=fc)],
                ),
            )
        ]
    )

    model_calls = 0

    async def fake_generate_content_stream(model, contents, config):
        nonlocal model_calls
        model_calls += 1
        if model_calls == 1:
            async def gen():
                yield turn1_chunk
            return gen()
        raise AssertionError("Model must not be called for a second turn after steer")

    client = MagicMock()
    client.aio.models.generate_content_stream = fake_generate_content_stream

    adapter = _FakeAdapter(
        delay=0.05,
        result={"answer": 42},
        on_start=lambda _fc: (events.append("tool_start"), stop_event.set()),
        on_finish=lambda _fc: events.append("tool_finish"),
    )

    chunks = []
    async for ch in stream_generate_content_loop(
        client=client,
        model_name="gemini-test",
        contents=[types.Content(role="user", parts=[types.Part.from_text(text="hi")])],
        config=types.GenerateContentConfig(),
        adapters_map={"slow_tool": adapter},
        stop_event=stop_event,
    ):
        chunks.append(ch)

    assert model_calls == 1
    assert adapter.calls == 1
    assert events == ["tool_start", "tool_finish"]
    # First chunk is the functionCall, second chunk is the completed functionResponse
    assert len(chunks) == 2
    assert chunks[1].candidates[0].content.parts[0].function_response.response == {"answer": 42}


@pytest.mark.asyncio
async def test_gemini_stream_steer_stops_mid_text():
    stop_event = asyncio.Event()
    gate = asyncio.Event()

    async def fake_generate_content_stream(model, contents, config):
        async def gen():
            yield types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        index=0,
                        content=types.Content(role="model", parts=[types.Part.from_text(text="part 1 ")]),
                    )
                ]
            )
            stop_event.set()
            await gate.wait()  # Would hang forever if steer didn't interrupt waiting for next chunk
            yield types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        index=0,
                        content=types.Content(role="model", parts=[types.Part.from_text(text="part 2")]),
                    )
                ]
            )
        return gen()

    client = MagicMock()
    client.aio.models.generate_content_stream = fake_generate_content_stream

    chunks = []
    async for ch in stream_generate_content_loop(
        client=client,
        model_name="gemini-test",
        contents=[types.Content(role="user", parts=[types.Part.from_text(text="hi")])],
        config=types.GenerateContentConfig(),
        adapters_map={},
        stop_event=stop_event,
    ):
        chunks.append(ch)

    assert len(chunks) == 1
    assert chunks[0].candidates[0].content.parts[0].text == "part 1 "


@pytest.mark.asyncio
async def test_openai_stream_steer_finishes_tool_and_skips_next_turn():
    stop_event = asyncio.Event()
    events = []
    upstream_calls = 0

    sse_body = (
        'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"gpt-test","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"tc1","type":"function","function":{"name":"slow_tool","arguments":"{\\"a\\":1}"}}]},"finish_reason":null}]}\n\n'
        'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"gpt-test","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        'data: [DONE]\n\n'
    ).encode("utf-8")

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        if upstream_calls > 1:
            raise AssertionError("OpenAI upstream must not be called again after steer")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body)

    adapter = _FakeAdapter(
        delay=0.05,
        result={"ok": "done"},
        on_start=lambda _fc: (events.append("tool_start"), stop_event.set()),
        on_finish=lambda _fc: events.append("tool_finish"),
    )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        out = []
        async for ch in stream_openai_chat_completions_loop(
            http_client=http_client,
            target_url="https://example.test/v1/chat/completions",
            headers={"Content-Type": "application/json"},
            payload={"model": "gpt-test", "messages": [{"role": "user", "content": "go"}]},
            adapters_map={"slow_tool": adapter},
            stop_event=stop_event,
        ):
            out.append(ch)

    assert upstream_calls == 1
    assert adapter.calls == 1
    assert events == ["tool_start", "tool_finish"]
    tool_results = [
        ev for ch in out for ev in (ch.get("mcp_events") or []) if ev.get("type") == "tool_result"
    ]
    assert len(tool_results) == 1
    assert tool_results[0]["response"] == {"ok": "done"}
    assert out[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_openai_stream_steer_stops_mid_text():
    stop_event = asyncio.Event()
    gate = asyncio.Event()

    class _HangingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield (
                'data: {"id":"c2","object":"chat.completion.chunk","created":1,"model":"gpt-test",'
                '"choices":[{"index":0,"delta":{"content":"hello "},"finish_reason":null}]}\n\n'
            ).encode("utf-8")
            await gate.wait()

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_HangingStream())

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        out = []
        async for ch in stream_openai_chat_completions_loop(
            http_client=http_client,
            target_url="https://example.test/v1/chat/completions",
            headers={"Content-Type": "application/json"},
            payload={"model": "gpt-test", "messages": [{"role": "user", "content": "go"}]},
            adapters_map={},
            stop_event=stop_event,
        ):
            out.append(ch)
            if ch["choices"][0]["delta"].get("content") == "hello ":
                stop_event.set()

    assert out[0]["choices"][0]["delta"]["content"] == "hello "
    assert out[-1]["choices"][0]["finish_reason"] == "stop"
