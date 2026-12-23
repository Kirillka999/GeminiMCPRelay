"""Tests for POST /v1/mcp/call direct tool invocation endpoint."""
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from gemini_mcp_relay.mcp_manager import MCPConnectionManager, MCPServerAdapter, ServerState
from gemini_mcp_relay.server.main import app

client = TestClient(app)


def _install_fake_server(monkeypatch, server_name="demo", tool_result="ok", is_error=False):
    captured = {}

    class _FakeSession:
        async def call_tool(self, name, args):
            captured["name"] = name
            captured["args"] = args
            return SimpleNamespace(
                isError=is_error,
                structuredContent=None,
                content=[SimpleNamespace(type="text", text=tool_result)],
            )

    async def _fake_add_server(self, name, config, skip_rebuild=False, raise_on_error=True):
        captured["server_name"] = name
        captured["server_config"] = config
        stack = SimpleNamespace(aclose=AsyncMock())
        session = _FakeSession()
        adapter = MCPServerAdapter(name, session)
        self.servers[name] = ServerState(stack, session, adapter)

    monkeypatch.setattr(MCPConnectionManager, "add_server", _fake_add_server)
    return captured


def test_mcp_call_with_inline_server(monkeypatch):
    captured = _install_fake_server(monkeypatch, tool_result='{"answer": 42}')

    resp = client.post(
        "/v1/mcp/call",
        json={
            "server": {"name": "calc", "url": "https://example.com/mcp", "type": "http", "headers": {"X-API-Key": "k"}},
            "tool": "add",
            "arguments": {"a": 20, "b": 22},
            "timeout": 30,
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "server": "calc",
        "tool": "add",
        "isError": False,
        "result": {"answer": 42},
    }
    assert captured["server_name"] == "calc"
    assert captured["name"] == "add"
    assert captured["args"] == {"a": 20, "b": 22}


def test_mcp_call_with_header_list_and_server_name(monkeypatch):
    captured = _install_fake_server(monkeypatch, tool_result="hello world")
    servers = [
        {"id": "one", "url": "https://one.example/mcp"},
        {"id": "two", "url": "https://two.example/mcp/sse", "type": "sse"},
    ]
    header = base64.b64encode(json.dumps(servers).encode("utf-8")).decode("utf-8")

    resp = client.post(
        "/v1/mcp/call",
        headers={"x-mcp-servers": header},
        json={"server_name": "two", "tool": "greet"},
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "server": "two",
        "tool": "greet",
        "isError": False,
        "result": "hello world",
    }
    assert captured["server_config"]["type"] == "sse"
    assert captured["args"] == {}


def test_mcp_call_tool_error_returns_is_error_true(monkeypatch):
    _install_fake_server(monkeypatch, tool_result="boom", is_error=True)

    resp = client.post(
        "/v1/mcp/call",
        json={"server": {"url": "https://example.com/mcp"}, "tool": "fail_me"},
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "server": "default",
        "tool": "fail_me",
        "isError": True,
        "error": "boom",
    }


def test_mcp_call_rejects_missing_tool():
    resp = client.post(
        "/v1/mcp/call",
        json={"server": {"url": "https://example.com/mcp"}},
    )
    assert resp.status_code == 400
    assert "tool" in resp.json()["detail"].lower()


def test_mcp_call_rejects_missing_server():
    resp = client.post("/v1/mcp/call", json={"tool": "ping"})
    assert resp.status_code == 400


def test_mcp_call_rejects_non_dict_arguments():
    resp = client.post(
        "/v1/mcp/call",
        json={"server": {"url": "https://example.com/mcp"}, "tool": "ping", "arguments": ["bad"]},
    )
    assert resp.status_code == 400
    assert "arguments" in resp.json()["detail"].lower()


def test_mcp_call_rejects_invalid_timeout():
    resp = client.post(
        "/v1/mcp/call",
        json={"server": {"url": "https://example.com/mcp"}, "tool": "ping", "timeout": 9999},
    )
    assert resp.status_code == 400


def test_mcp_call_rejects_stdio_transport():
    resp = client.post(
        "/v1/mcp/call",
        json={"server": {"name": "local", "command": "npx"}, "tool": "ping"},
    )
    assert resp.status_code == 400
    assert "stdio" in resp.json()["detail"].lower()


def test_mcp_call_rejects_ambiguous_header():
    servers = {
        "a": {"url": "https://a.example/mcp"},
        "b": {"url": "https://b.example/mcp"},
    }
    header = base64.b64encode(json.dumps(servers).encode("utf-8")).decode("utf-8")
    resp = client.post(
        "/v1/mcp/call",
        headers={"x-mcp-servers": header},
        json={"tool": "ping"},
    )
    assert resp.status_code == 400
    assert "multiple servers" in resp.json()["detail"].lower()
