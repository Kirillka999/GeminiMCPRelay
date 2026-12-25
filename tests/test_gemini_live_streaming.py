import asyncio
from types import SimpleNamespace

import pytest
from google.genai import types

from gemini_mcp_relay.orchestrator import stream_generate_content_loop


def _chunk(*parts, finish=None) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(index=0, finish_reason=finish, content=types.Content(role="model", parts=list(parts)))
        ]
    )


def _text(text: str) -> types.Part:
    return types.Part.from_text(text=text)


def _call(name: str) -> types.Part:
    return types.Part(function_call=types.FunctionCall(id=f"id_{name}", name=name, args={}))


def _client(*turns):
    """Fake client: each turn is an async generator function; records the contents sent per call."""
    seen = []

    async def generate_content_stream(model, contents, config):
        seen.append(list(contents))
        return turns[len(seen) - 1]()

    return SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=generate_content_stream))
    ), seen


def _loop(client, adapters=None, **kwargs):
    return stream_generate_content_loop(
        client, "m", [types.Content(role="user", parts=[_text("hi")])], types.GenerateContentConfig(), adapters or {}, **kwargs
    )


def _texts(chunks) -> list:
    return [p.text for c in chunks for p in c.candidates[0].content.parts if p.text is not None]


@pytest.mark.asyncio
async def test_text_is_delivered_before_the_turn_ends():
    gate = asyncio.Event()

    async def turn():
        yield _chunk(_text("Hello"))
        await gate.wait()
        yield _chunk(_text(" world"), finish=types.FinishReason.STOP)

    client, _ = _client(turn)
    stream = _loop(client)

    first = await asyncio.wait_for(stream.__anext__(), timeout=1)
    assert _texts([first]) == ["Hello"]

    gate.set()
    assert _texts([c async for c in stream]) == [" world"]


@pytest.mark.asyncio
async def test_leading_empty_chunks_are_held_and_kept_in_order():
    gate = asyncio.Event()

    async def turn():
        yield _chunk(_text(""))
        yield _chunk(_text(" \n"))
        yield _chunk(_text("answer"))
        await gate.wait()
        yield _chunk(finish=types.FinishReason.STOP)

    client, seen = _client(turn)
    stream = _loop(client)

    got = [await asyncio.wait_for(stream.__anext__(), timeout=1) for _ in range(3)]
    assert _texts(got) == ["", " \n", "answer"]

    gate.set()
    rest = [c async for c in stream]
    assert [c.candidates[0].finish_reason for c in rest] == [types.FinishReason.STOP]
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_empty_attempt_is_retried_without_leaking_its_chunks():
    async def empty():
        yield _chunk(_text(""))
        yield _chunk(_text("  "), finish=types.FinishReason.STOP)

    async def good():
        yield _chunk(_text("ok"), finish=types.FinishReason.STOP)

    client, seen = _client(empty, good)
    assert _texts([c async for c in _loop(client)]) == ["ok"]
    assert len(seen) == 2


@pytest.mark.asyncio
async def test_text_before_a_tool_call_is_live_and_history_is_complete():
    gate = asyncio.Event()

    async def first():
        yield _chunk(_text("Searching"))
        await gate.wait()
        yield _chunk(_call("tool"), finish=types.FinishReason.STOP)

    async def second():
        yield _chunk(_text("Done"), finish=types.FinishReason.STOP)

    async def call_tool_raw(fc):
        return "result", {"result": 42}

    client, seen = _client(first, second)
    stream = _loop(client, {"tool": SimpleNamespace(call_tool_raw=call_tool_raw)})

    assert _texts([await asyncio.wait_for(stream.__anext__(), timeout=1)]) == ["Searching"]
    gate.set()
    rest = [c async for c in stream]

    parts = [p for c in rest for p in c.candidates[0].content.parts]
    assert parts[0].function_call.name == "tool"
    assert parts[1].function_response.response == {"result": 42}
    assert parts[2].text == "Done"

    model_turn, tool_turn = seen[1][-2:]
    assert [model_turn.role, tool_turn.role] == ["model", "user"]
    assert model_turn.parts[0].text == "Searching"
    assert model_turn.parts[1].function_call.name == "tool"
    assert tool_turn.parts[0].function_response.response == {"result": 42}


@pytest.mark.asyncio
async def test_error_mid_stream_keeps_text_already_received():
    async def turn():
        yield _chunk(_text("partial"))
        raise RuntimeError("upstream died")

    client, seen = _client(turn)
    texts = _texts([c async for c in _loop(client)])

    assert texts[0] == "partial"
    assert "upstream died" in texts[1]
    assert len(texts) == 2 and len(seen) == 1


@pytest.mark.asyncio
async def test_chunks_are_passed_through_live_when_empty_response_fix_is_off():
    gate = asyncio.Event()

    async def turn():
        yield _chunk(_text(""))
        await gate.wait()

    client, seen = _client(turn)
    stream = _loop(client, fix_gemini_empty_response=False)

    assert _texts([await asyncio.wait_for(stream.__anext__(), timeout=1)]) == [""]
    gate.set()
    assert [c async for c in stream] == []
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_closing_the_consumer_closes_the_upstream_stream():
    closed = asyncio.Event()

    async def turn():
        try:
            yield _chunk(_text("a"))
            await asyncio.sleep(60)
        finally:
            closed.set()

    client, _ = _client(turn)
    stream = _loop(client)
    await asyncio.wait_for(stream.__anext__(), timeout=1)
    await stream.aclose()
    assert closed.is_set()


@pytest.mark.asyncio
async def test_tool_call_is_not_exposed_when_the_turn_fails():
    """A call the relay will never execute must not reach the client: it would stay unanswered."""

    async def turn():
        yield _chunk(_text("Searching"))
        yield _chunk(_call("tool"))
        raise RuntimeError("upstream died")

    client, _ = _client(turn)
    chunks = [c async for c in _loop(client)]

    assert _texts(chunks)[0] == "Searching"
    assert "upstream died" in _texts(chunks)[1]
    assert not any(c.function_calls for c in chunks)


@pytest.mark.asyncio
async def test_steer_after_a_tool_call_began_reads_the_turn_to_the_end():
    stop_event = asyncio.Event()

    async def turn():
        yield _chunk(_text("Searching"))
        yield _chunk(_call("tool"))
        stop_event.set()
        await asyncio.sleep(0.05)
        yield _chunk(_text("tail"), finish=types.FinishReason.STOP)

    async def call_tool_raw(fc):
        return "result", {"result": 42}

    client, seen = _client(turn)
    adapters = {"tool": SimpleNamespace(call_tool_raw=call_tool_raw)}
    parts = [
        p
        async for c in _loop(client, adapters, stop_event=stop_event)
        for p in c.candidates[0].content.parts
    ]

    assert parts[0].text == "Searching"
    assert parts[1].function_call.name == "tool"
    assert parts[2].text == "tail"
    assert parts[3].function_response.response == {"result": 42}
    assert len(parts) == 4 and len(seen) == 1
