import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from gemini_mcp_relay.openai_orchestrator import (
    OpenAIUpstreamError,
    openai_chat_completions_loop,
    stream_openai_chat_completions_loop,
)

URL = "https://example.test/v1/chat/completions"
TOOL_CALL = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "tool", "arguments": "{}"}}


def _delta(delta, finish=None, **extra) -> dict:
    return {
        "id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra,
    }


def _sse(*chunks) -> httpx.Response:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


def _message(message, finish="stop") -> httpx.Response:
    return httpx.Response(200, json={
        "id": "c", "object": "chat.completion", "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}],
    })


EMPTY_STREAM = lambda: _sse(_delta({"role": "assistant", "content": ""}), _delta({}, "stop"))


def _client(*responses, repeat_last=False):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        i = len(bodies) - 1
        r = responses[min(i, len(responses) - 1) if repeat_last else i]
        return r() if callable(r) else r

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), bodies


def _adapters():
    async def call_tool_raw(fc):
        return "result", {"result": 42}

    return {"tool": SimpleNamespace(call_tool_raw=call_tool_raw)}


async def _stream(client, adapters=None, **kwargs):
    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    return [c async for c in stream_openai_chat_completions_loop(client, URL, {}, payload, adapters or {}, **kwargs)]


async def _complete(client, adapters=None, **kwargs):
    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    return await openai_chat_completions_loop(client, URL, {}, payload, adapters or {}, **kwargs)


def _content(chunks) -> str:
    return "".join(ch["delta"].get("content") or "" for c in chunks for ch in c.get("choices", []))


def _finishes(chunks) -> list:
    return [ch["finish_reason"] for c in chunks for ch in c.get("choices", []) if ch["finish_reason"]]


@pytest.mark.asyncio
async def test_stream_retries_empty_attempts_and_does_not_leak_them():
    client, bodies = _client(
        httpx.Response(200, content=b""),  # nothing at all
        _sse(),  # only [DONE]
        EMPTY_STREAM(),  # role + finish, no text
        _sse(_delta({"content": " \n\t "}), _delta({}, "stop")),  # whitespace only
        _sse(_delta({"role": "assistant", "content": ""}), _delta({"content": "ok"}), _delta({}, "stop")),
    )
    chunks = await _stream(client)

    assert len(bodies) == 5
    assert all(b == bodies[0] for b in bodies)
    assert [c["choices"][0]["delta"] for c in chunks] == [{"role": "assistant", "content": ""}, {"content": "ok"}, {}]
    assert _finishes(chunks) == ["stop"]


@pytest.mark.asyncio
async def test_stream_reports_error_when_retries_are_exhausted():
    client, bodies = _client(EMPTY_STREAM, repeat_last=True)
    chunks = await _stream(client)

    assert len(bodies) == 6  # 1 initial + 5 retries
    assert len(chunks) == 1
    assert "empty response after 5 retries" in _content(chunks)
    assert _finishes(chunks) == ["stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("delta", [
    {"content": "x"},
    {"reasoning_content": "thinking"},
    {"reasoning": "thinking"},
    {"thought": "thinking"},
    {"refusal": "no"},
    {"images": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]},
    {"audio": {"data": "AA=="}},
])
async def test_stream_does_not_retry_meaningful_output(delta):
    client, bodies = _client(_sse(_delta(delta), _delta({}, "stop")))
    chunks = await _stream(client)

    assert len(bodies) == 1
    assert chunks[0]["choices"][0]["delta"] == delta


@pytest.mark.asyncio
async def test_stream_retries_empty_answer_after_a_tool_call():
    client, bodies = _client(
        _sse(_delta({"tool_calls": [TOOL_CALL]}, "tool_calls")),
        EMPTY_STREAM(),
        _sse(_delta({"content": "done"}), _delta({}, "stop")),
    )
    chunks = await _stream(client, _adapters())

    assert _content(chunks) == "done"
    assert [e["type"] for c in chunks for e in c.get("mcp_events", [])] == ["tool_call", "tool_result"]
    assert bodies[1]["messages"] == bodies[2]["messages"]  # the tool ran once, history is untouched
    assert [m["role"] for m in bodies[2]["messages"]] == ["user", "assistant", "tool"]


@pytest.mark.asyncio
async def test_stream_retry_counter_resets_after_a_successful_turn():
    client, bodies = _client(
        *[EMPTY_STREAM() for _ in range(5)],
        _sse(_delta({"tool_calls": [TOOL_CALL]}, "tool_calls")),
        *[EMPTY_STREAM() for _ in range(5)],
        _sse(_delta({"content": "done"}), _delta({}, "stop")),
    )
    chunks = await _stream(client, _adapters())

    assert _content(chunks) == "done"
    assert len(bodies) == 12


@pytest.mark.asyncio
async def test_retries_do_not_count_as_turns():
    client, _ = _client(EMPTY_STREAM(), _sse(_delta({"content": "ok"}), _delta({}, "stop")))
    assert _content(await _stream(client, max_turns=1)) == "ok"

    client, _ = _client(_message({"content": ""}), _message({"content": "ok"}))
    _, data, _ = await _complete(client, max_turns=1)
    assert data["choices"][0]["message"]["content"] == "ok"


@pytest.mark.asyncio
async def test_stream_text_is_still_delivered_live():
    gate = asyncio.Event()

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield f"data: {json.dumps(_delta({'content': 'Hello'}))}\n\n".encode()
            await gate.wait()
            yield f"data: {json.dumps(_delta({}, 'stop'))}\n\ndata: [DONE]\n\n".encode()

    client, _ = _client(httpx.Response(200, stream=Body()))
    payload = {"model": "m", "messages": []}
    stream = stream_openai_chat_completions_loop(client, URL, {}, payload, {})

    first = await asyncio.wait_for(stream.__anext__(), timeout=1)
    assert _content([first]) == "Hello"
    gate.set()
    assert _finishes([c async for c in stream]) == ["stop"]


@pytest.mark.asyncio
async def test_stream_keeps_usage_chunk_of_a_normal_answer():
    usage = {"id": "c", "object": "chat.completion.chunk", "choices": [], "usage": {"total_tokens": 7}}
    client, _ = _client(_sse(_delta({"content": "ok"}), _delta({}, "stop"), usage))
    assert (await _stream(client))[-1] == usage


@pytest.mark.asyncio
async def test_stream_steer_on_empty_output_stops_without_retrying():
    stop_event = asyncio.Event()

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield f"data: {json.dumps(_delta({'role': 'assistant', 'content': ''}))}\n\n".encode()
            stop_event.set()
            await asyncio.sleep(60)

    client, bodies = _client(httpx.Response(200, stream=Body()))
    chunks = await asyncio.wait_for(_stream(client, stop_event=stop_event), timeout=2)

    assert len(bodies) == 1
    assert _content(chunks) == ""
    assert _finishes(chunks) == ["stop"]


@pytest.mark.asyncio
async def test_nonstream_retries_empty_then_returns_answer():
    client, bodies = _client(
        httpx.Response(200, json={"id": "c", "object": "chat.completion", "choices": []}),
        _message({"content": None}),
        _message({"content": "  "}),
        _message({"content": "ok"}),
    )
    status, data, _ = await _complete(client)

    assert (status, data["choices"][0]["message"]["content"]) == (200, "ok")
    assert len(bodies) == 4


@pytest.mark.asyncio
async def test_nonstream_reports_error_when_retries_are_exhausted():
    client, bodies = _client(lambda: _message({"content": ""}), repeat_last=True)
    status, data, _ = await _complete(client)

    assert len(bodies) == 6
    assert status == 200
    assert "empty response after 5 retries" in data["choices"][0]["message"]["content"]
    assert data["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_upstream_errors_are_not_treated_as_empty_responses():
    error = {"error": {"message": "quota", "code": 429}}
    client, bodies = _client(httpx.Response(429, json=error))
    assert (await _complete(client))[:2] == (429, error)
    assert len(bodies) == 1

    client, bodies = _client(httpx.Response(200, json=error))
    assert (await _complete(client))[:2] == (200, error)
    assert len(bodies) == 1

    # Same, but next to a normal-looking empty choice
    body = {**error, "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "error"}]}
    client, bodies = _client(httpx.Response(200, json=body))
    assert (await _complete(client))[:2] == (200, body)
    assert len(bodies) == 1

    body = {"choices": [{"index": 0, "message": {"content": ""}, "finish_reason": "error", **error}]}
    client, bodies = _client(httpx.Response(200, json=body))
    assert (await _complete(client))[:2] == (200, body)
    assert len(bodies) == 1


@pytest.mark.asyncio
async def test_stream_error_chunks_are_not_treated_as_empty_responses():
    error = {"error": {"message": "provider disconnected", "code": 502}}
    in_choice = _delta({"content": ""}, "error")
    in_choice["choices"][0].update(error)

    for chunk in (_delta({"content": ""}, "error", **error), in_choice):
        client, bodies = _client(_sse(_delta({"role": "assistant", "content": ""}), chunk))
        assert (await _stream(client))[-1] == chunk
        assert len(bodies) == 1

    for chunk in (error, {**error, "choices": []}):
        client, bodies = _client(_sse(chunk))
        with pytest.raises(OpenAIUpstreamError, match="provider disconnected"):
            await _stream(client)
        assert len(bodies) == 1


@pytest.mark.asyncio
async def test_null_error_field_is_not_an_error():
    client, bodies = _client(_sse(
        _delta({"content": "ok"}, error=None), _delta({}, "stop"), {"choices": [], "error": None, "usage": {"total_tokens": 7}}
    ))
    chunks = await _stream(client)
    assert _content(chunks) == "ok"
    assert chunks[-1]["usage"] == {"total_tokens": 7}
    assert len(bodies) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("lead", [[], [{"content": "Hel"}]])
async def test_stream_without_done_and_trailing_newline_keeps_the_last_chunk(lead):
    chunks = [_delta(d) for d in lead] + [_delta({"content": "lo"}, "stop")]
    body = "\n\n".join(f"data: {json.dumps(c)}" for c in chunks)
    client, bodies = _client(httpx.Response(200, content=body.encode()))

    assert await _stream(client) == chunks
    assert len(bodies) == 1


@pytest.mark.asyncio
async def test_nonstream_retry_counter_resets_after_a_successful_turn():
    client, bodies = _client(
        *[_message({"content": ""}) for _ in range(5)],
        _message({"content": None, "tool_calls": [TOOL_CALL]}, "tool_calls"),
        *[_message({"content": ""}) for _ in range(5)],
        _message({"content": "done"}),
    )
    _, data, _ = await _complete(client, _adapters())

    assert data["choices"][0]["message"]["content"] == "done"
    assert len(bodies) == 12
