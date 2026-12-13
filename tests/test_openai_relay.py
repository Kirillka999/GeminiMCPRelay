import base64
import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fastapi.testclient import TestClient

from gemini_mcp_relay.mcp_manager import MCPConnectionManager
from gemini_mcp_relay.openai_orchestrator import inject_openai_tools
from gemini_mcp_relay.server.api import _build_openai_target_url
from gemini_mcp_relay.server.main import app


client = TestClient(app)


def test_build_openai_target_url():
    assert _build_openai_target_url("https://api.openai.com/v1", "v1/chat/completions") == "https://api.openai.com/v1/chat/completions"
    assert _build_openai_target_url("https://openrouter.ai/api/v1", "chat/completions") == "https://openrouter.ai/api/v1/chat/completions"
    assert _build_openai_target_url("https://universal-gateway.ainetwork.qzz.io", "v1/chat/completions") == "https://universal-gateway.ainetwork.qzz.io/v1/chat/completions"
    assert _build_openai_target_url("https://universal-gateway.ainetwork.qzz.io", "chat/completions") == "https://universal-gateway.ainetwork.qzz.io/v1/chat/completions"
    assert _build_openai_target_url("https://generativelanguage.googleapis.com/v1beta/openai", "v1/chat/completions") == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def test_inject_openai_tools_deduplicates_and_skips_empty():
    payload = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
    assert inject_openai_tools(payload, []) == payload

    mcp_tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search web",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
            },
        }
    ]
    injected = inject_openai_tools(payload, mcp_tools)
    assert len(injected["tools"]) == 1
    assert injected["tools"][0]["function"]["name"] == "search"

    injected_again = inject_openai_tools(injected, mcp_tools)
    assert len(injected_again["tools"]) == 1


def _make_fake_manager():
    manager = MCPConnectionManager()
    adapter = MagicMock()
    adapter.call_tool_raw = AsyncMock(return_value=("result", {"result": {"answer": 42}}))
    manager.adapters_map["calc"] = adapter
    manager.openai_tools = [
        {
            "type": "function",
            "function": {
                "name": "calc",
                "description": "Calculate expression",
                "parameters": {
                    "type": "object",
                    "properties": {"expr": {"type": ["string", "null"]}},
                    "required": ["expr"],
                },
            },
        }
    ]
    manager.connect_all_from_config = AsyncMock()
    manager.close = AsyncMock()
    return manager


def test_openai_chat_completions_non_stream_injects_tools_and_loops():
    captured_bodies = []
    captured_headers = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        if len(captured_bodies) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": "gpt-4o",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "calc", "arguments": '{"expr": "6*7"}'},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-2",
                "object": "chat.completion",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "The answer is 42."},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fake_manager = _make_fake_manager()
    base_url_b64 = base64.b64encode(b"https://api.openai.com/v1").decode("utf-8")
    mcp_b64 = base64.b64encode(b"{}").decode("utf-8")

    with (
        patch("gemini_mcp_relay.server.api.get_proxy_client", return_value=mock_client),
        patch("gemini_mcp_relay.server.api.MCPConnectionManager.from_http_headers", return_value=(fake_manager, {})),
    ):
        resp = client.post(
            "/v1/chat/completions",
            headers={
                "x-base-url": base_url_b64,
                "x-mcp-servers": mcp_b64,
                "x-target-api-key": "sk-target-secret",
                "x-api-key": "relay-secret",
            },
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "What is 6*7?"}],
                "stream": False,
            },
        )

    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "The answer is 42."
    assert len(captured_bodies) == 2

    # First turn must have MCP tool schemas injected
    assert captured_bodies[0]["tools"][0]["function"]["name"] == "calc"
    assert captured_bodies[0]["tools"][0]["function"]["parameters"]["properties"]["expr"]["type"] == ["string", "null"]

    # Second turn must include tool result message and target auth key (not relay key)
    assert captured_headers[0]["authorization"] == "Bearer sk-target-secret"
    assert "x-mcp-servers" not in captured_headers[0]
    assert captured_bodies[1]["messages"][-1]["role"] == "tool"
    assert captured_bodies[1]["messages"][-1]["tool_call_id"] == "call_1"
    assert json.loads(captured_bodies[1]["messages"][-1]["content"]) == {"result": {"answer": 42}}


def test_openai_chat_completions_stream_injects_tools_and_emits_mcp_events():
    captured_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        if len(captured_bodies) == 1:
            sse = (
                'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_9","type":"function","function":{"name":"calc","arguments":"{\\"expr\\":\\"6*"}}]},"finish_reason":null}]}\n\n'
                'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"7\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
                'data: [DONE]\n\n'
            )
            return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

        sse = (
            'data: {"id":"c2","object":"chat.completion.chunk","created":2,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"42"},"finish_reason":null}]}\n\n'
            'data: {"id":"c2","object":"chat.completion.chunk","created":2,"model":"gpt-4o","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fake_manager = _make_fake_manager()
    base_url_b64 = base64.b64encode(b"https://api.openai.com/v1").decode("utf-8")
    mcp_b64 = base64.b64encode(b"{}").decode("utf-8")

    with (
        patch("gemini_mcp_relay.server.api.get_proxy_client", return_value=mock_client),
        patch("gemini_mcp_relay.server.api.MCPConnectionManager.from_http_headers", return_value=(fake_manager, {})),
    ):
        resp = client.post(
            "/v1/chat/completions",
            headers={
                "x-base-url": base_url_b64,
                "x-mcp-servers": mcp_b64,
                "Authorization": "Bearer sk-openai-test",
            },
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "6*7?"}],
                "stream": True,
            },
        )

    assert resp.status_code == 200
    events = []
    for line in resp.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            events.append(json.loads(line[6:]))

    mcp_events = [ev for chunk in events for ev in chunk.get("mcp_events", [])]
    assert [e["type"] for e in mcp_events] == ["tool_call", "tool_result"]
    assert mcp_events[0]["name"] == "calc"
    assert mcp_events[0]["args"] == {"expr": "6*7"}
    assert mcp_events[1]["response"] == {"result": {"answer": 42}}

    text_chunks = [c["choices"][0]["delta"].get("content") for c in events if c.get("choices") and c["choices"][0]["delta"].get("content")]
    assert text_chunks == ["42"]
    assert captured_bodies[0]["tools"][0]["function"]["name"] == "calc"
