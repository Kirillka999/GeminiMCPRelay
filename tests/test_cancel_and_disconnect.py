"""
Tests verifying cancellation vs disconnect semantics:
1. Plain disconnects (WS drop or HTTP client disconnect) MUST NOT cancel running tool loops.
2. Explicit cancel (WS action='cancel', POST /v1/mcp/cancel, DELETE /v1/chat/requests/{id})
   MUST immediately cancel in-flight tool execution and clean up MCP connections.
"""
import asyncio
import base64
import json
import threading
import time
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import types

from gemini_mcp_relay.mcp_manager import MCPConnectionManager
from gemini_mcp_relay.server.api import with_heartbeat
from gemini_mcp_relay.server.main import app
from gemini_mcp_relay.server.task_store import active_requests, task_store


client = TestClient(app)


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _make_slow_manager(started_event: threading.Event, finished_event: threading.Event, cancelled_event: threading.Event):
    manager = MCPConnectionManager()
    adapter = MagicMock()

    async def slow_call_tool_raw(fc, timeout=None):
        started_event.set()
        try:
            await asyncio.sleep(5.0)
            finished_event.set()
            return "result", {"result": {"ok": True}}
        except asyncio.CancelledError:
            cancelled_event.set()
            raise

    adapter.call_tool_raw = slow_call_tool_raw
    manager.adapters_map["slow_tool"] = adapter
    manager.mcp_declarations = [
        types.FunctionDeclaration(name="slow_tool", description="Slow tool", parameters_json_schema={"type": "object"})
    ]
    manager.openai_tools = [
        {
            "type": "function",
            "function": {"name": "slow_tool", "description": "Slow tool", "parameters": {"type": "object"}},
        }
    ]
    manager.connect_all_from_config = AsyncMock()
    manager.close = AsyncMock()
    return manager


@pytest.mark.asyncio
async def test_plain_heartbeat_disconnect_does_not_cancel_producer():
    """Closing the StreamingResponse generator on network disconnect must NOT cancel the producer loop."""
    producer_finished = asyncio.Event()
    producer_cancelled = False

    async def slow_producer():
        nonlocal producer_cancelled
        try:
            yield "data: first\n\n"
            await asyncio.sleep(0.08)
            producer_finished.set()
            yield "data: second\n\n"
        except asyncio.CancelledError:
            producer_cancelled = True
            raise

    wrapped = with_heartbeat(slow_producer(), interval=1.0)
    first_item = await wrapped.__anext__()
    assert first_item == "data: first\n\n"

    # Simulate HTTP client disconnect before producer finishes
    await wrapped.aclose()

    await asyncio.wait_for(producer_finished.wait(), timeout=2.0)
    assert not producer_cancelled


def test_ws_disconnect_keeps_tool_running_and_resume_receives_result():
    """A plain WebSocket disconnect must keep the background tool loop running for reconnect/resume."""
    task_id = f"task_disc_{uuid.uuid4().hex}"
    started = threading.Event()
    finished = threading.Event()
    cancelled = threading.Event()
    release_tool = threading.Event()

    manager = MCPConnectionManager()
    adapter = MagicMock()

    async def gated_tool(fc, timeout=None):
        started.set()
        try:
            while not release_tool.is_set():
                await asyncio.sleep(0.02)
            finished.set()
            return "result", {"result": {"value": "survived_disconnect"}}
        except asyncio.CancelledError:
            cancelled.set()
            raise

    adapter.call_tool_raw = gated_tool
    manager.adapters_map["slow_tool"] = adapter
    manager.mcp_declarations = [
        types.FunctionDeclaration(name="slow_tool", description="Slow tool", parameters_json_schema={"type": "object"})
    ]
    manager.connect_all_from_config = AsyncMock()
    manager.close = AsyncMock()

    turn = 0

    async def fake_stream(client_arg, model_name, contents, config, adapters_map, stop_event=None):
        nonlocal turn
        turn += 1
        if turn == 1:
            fc = types.FunctionCall(id="call_1", name="slow_tool", args={})
            yield types.GenerateContentResponse(
                candidates=[types.Candidate(index=0, content=types.Content(role="model", parts=[types.Part(function_call=fc)]))]
            )
            part = await adapters_map["slow_tool"].call_tool_raw(fc)
            yield types.GenerateContentResponse(
                candidates=[types.Candidate(index=0, content=types.Content(role="model", parts=[types.Part.from_function_response(name="slow_tool", response=part[1])]))]
            )
        yield types.GenerateContentResponse(
            candidates=[types.Candidate(index=0, content=types.Content(role="model", parts=[types.Part.from_text(text="Done after reconnect")]))]
        )

    with (
        patch("gemini_mcp_relay.server.api.MCPConnectionManager.from_http_headers", return_value=(manager, {})),
        patch("gemini_mcp_relay.server.api.stream_generate_content_loop", side_effect=fake_stream),
        TestClient(app) as tc,
    ):
        with tc.websocket_connect("/ws/generate") as ws:
            ws.send_json({
                "action": "start",
                "protocol": "gemini",
                "task_id": task_id,
                "api_key": "fake-key",
                "base_url": "https://example.test",
                "model_name": "gemini-test",
                "payload": {"contents": []},
            })
            assert started.wait(timeout=2.0)

        # WS is now disconnected — release tool and verify it finishes without being cancelled
        release_tool.set()
        assert finished.wait(timeout=2.0)
        assert not cancelled.is_set()

        # Reconnect with resume and collect buffered output
        events = []
        with tc.websocket_connect("/ws/generate") as ws2:
            ws2.send_json({"action": "resume", "task_id": task_id, "resume_from_index": 0})
            while True:
                msg = ws2.receive_json()
                events.append(msg)
                if msg.get("type") == "done":
                    ws2.send_json({"action": "ack", "task_id": task_id, "final": True})
                    break
        assert any(ev.get("type") == "done" and ev.get("stopped_reason") is None for ev in events)


def test_explicit_http_cancel_stops_ws_tool_immediately():
    """POST /v1/mcp/cancel must immediately cancel a running WS task's tool call."""
    task_id = f"task_cancel_http_{uuid.uuid4().hex}"
    started = threading.Event()
    finished = threading.Event()
    cancelled = threading.Event()
    manager = _make_slow_manager(started, finished, cancelled)

    async def fake_model_stream(model, contents, config):
        async def gen():
            fc = types.FunctionCall(id="call_1", name="slow_tool", args={})
            yield types.GenerateContentResponse(
                candidates=[types.Candidate(index=0, content=types.Content(role="model", parts=[types.Part(function_call=fc)]))]
            )
        return gen()

    fake_client = MagicMock()
    fake_client.aio.models.generate_content_stream = fake_model_stream
    fake_client.aio.aclose = AsyncMock()

    with (
        patch("gemini_mcp_relay.server.api.MCPConnectionManager.from_http_headers", return_value=(manager, {})),
        patch("gemini_mcp_relay.server.api._initialize_client_and_config", return_value=(fake_client, [], types.GenerateContentConfig())),
        TestClient(app) as tc,
    ):
        with tc.websocket_connect("/ws/generate") as ws:
            ws.send_json({
                "action": "start",
                "protocol": "gemini",
                "task_id": task_id,
                "api_key": "fake-key",
                "base_url": "https://example.test",
                "model_name": "gemini-test",
                "payload": {"contents": []},
            })

            assert started.wait(timeout=2.0)

            # User clicks Stop -> frontend sends POST /v1/mcp/cancel
            resp = tc.post("/v1/mcp/cancel", json={"task_id": task_id, "request_id": task_id})
            assert resp.status_code == 200
            assert resp.json()["cancelled"] is True
            assert resp.json()["status"] == "cancelled"

            assert cancelled.wait(timeout=2.0)
            assert not finished.is_set()

            done_msg = ws.receive_json()
            while done_msg.get("type") != "done":
                done_msg = ws.receive_json()
            assert done_msg["stopped_reason"] == "cancelled"
            ws.send_json({"action": "ack", "task_id": task_id, "final": True})

        assert manager.close.await_count >= 1


def test_explicit_ws_cancel_message_stops_tool_immediately():
    """Sending {action: 'cancel'} over WebSocket must immediately cancel the running tool."""
    task_id = f"task_cancel_ws_{uuid.uuid4().hex}"
    started = threading.Event()
    finished = threading.Event()
    cancelled = threading.Event()
    manager = _make_slow_manager(started, finished, cancelled)

    async def fake_model_stream(model, contents, config):
        async def gen():
            fc = types.FunctionCall(id="call_1", name="slow_tool", args={})
            yield types.GenerateContentResponse(
                candidates=[types.Candidate(index=0, content=types.Content(role="model", parts=[types.Part(function_call=fc)]))]
            )
        return gen()

    fake_client = MagicMock()
    fake_client.aio.models.generate_content_stream = fake_model_stream
    fake_client.aio.aclose = AsyncMock()

    with (
        patch("gemini_mcp_relay.server.api.MCPConnectionManager.from_http_headers", return_value=(manager, {})),
        patch("gemini_mcp_relay.server.api._initialize_client_and_config", return_value=(fake_client, [], types.GenerateContentConfig())),
        TestClient(app) as tc,
    ):
        with tc.websocket_connect("/ws/generate") as ws:
            ws.send_json({
                "action": "start",
                "protocol": "gemini",
                "task_id": task_id,
                "api_key": "fake-key",
                "base_url": "https://example.test",
                "model_name": "gemini-test",
                "payload": {"contents": []},
            })

            assert started.wait(timeout=2.0)

            ws.send_json({"action": "cancel", "task_id": task_id})

            seen = []
            while True:
                msg = ws.receive_json()
                seen.append(msg)
                if msg.get("type") == "done":
                    ws.send_json({"action": "ack", "task_id": task_id, "final": True})
                    break

            assert any(m.get("type") == "cancelling" for m in seen)
            assert seen[-1]["stopped_reason"] == "cancelled"
            assert cancelled.wait(timeout=2.0)
            assert not finished.is_set()


@pytest.mark.asyncio
async def test_explicit_http_cancel_stops_sse_streaming_tool_loop():
    """POST /v1/mcp/cancel cancels an active HTTP SSE request registered via X-Request-Id."""
    request_id = f"req_{uuid.uuid4().hex}"
    started = threading.Event()
    finished = threading.Event()
    cancelled = threading.Event()
    manager = _make_slow_manager(started, finished, cancelled)

    sse_body = (
        'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"gpt-test","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"tc1","type":"function","function":{"name":"slow_tool","arguments":"{}"}}]},"finish_reason":null}]}\n\n'
        'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"gpt-test","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        'data: [DONE]\n\n'
    ).encode("utf-8")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body)

    mock_http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    transport = httpx.ASGITransport(app=app)

    with (
        patch("gemini_mcp_relay.server.api.get_proxy_client", return_value=mock_http_client),
        patch("gemini_mcp_relay.server.api.MCPConnectionManager.from_http_headers", return_value=(manager, {})),
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            async def run_stream():
                async with ac.stream(
                    "POST",
                    "/v1/chat/completions",
                    headers={
                        "x-base-url": _b64("https://api.openai.com/v1"),
                        "x-mcp-servers": _b64("{}"),
                        "x-request-id": request_id,
                    },
                    json={"model": "gpt-test", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                ) as resp:
                    async for _ in resp.aiter_lines():
                        pass

            stream_task = asyncio.create_task(run_stream())
            for _ in range(100):
                if started.is_set():
                    break
                await asyncio.sleep(0.02)
            assert started.is_set()

            cancel_resp = await ac.delete(f"/v1/chat/requests/{request_id}")
            assert cancel_resp.status_code == 200
            assert cancel_resp.json()["cancelled"] is True

            for _ in range(100):
                if cancelled.is_set():
                    break
                await asyncio.sleep(0.02)
            assert cancelled.is_set()
            await asyncio.wait_for(stream_task, timeout=2.0)
            assert not finished.is_set()
            assert manager.close.await_count >= 1


def test_cancel_endpoint_validates_missing_id_and_handles_unknown_id():
    resp_bad = client.post("/v1/mcp/cancel", json={})
    assert resp_bad.status_code == 400

    unknown_id = f"unknown_{uuid.uuid4().hex}"
    resp_missing = client.post("/v1/mcp/cancel", json={"request_id": unknown_id})
    assert resp_missing.status_code == 200
    assert resp_missing.json()["cancelled"] is False
    assert resp_missing.json()["status"] == "not_found"
    # Pre-cancelled ID is recorded briefly so an immediate start race is also aborted
    assert active_requests.is_cancelled(unknown_id)
