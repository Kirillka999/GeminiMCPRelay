"""Tests for MCP standard icons (SEP-973 / MCP 2025-11-25) extraction, sanitization, and /v1/mcp/tools."""
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from mcp import types as mcp_types

from gemini_mcp_relay.mcp_manager import (
    MCPConnectionManager,
    MCPServerAdapter,
    ServerState,
    _sanitize_icon_src,
    _serialize_icons,
)
from gemini_mcp_relay.server.main import app


client = TestClient(app)


def test_sanitize_icon_src_allows_safe_schemes_and_rejects_unsafe():
    assert _sanitize_icon_src("https://example.com/icon.png") == "https://example.com/icon.png"
    assert _sanitize_icon_src("http://localhost:3000/icon.svg") == "http://localhost:3000/icon.svg"

    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
    assert _sanitize_icon_src(f"data:image/png;base64,{png_b64}") == f"data:image/png;base64,{png_b64}"

    clean_svg = base64.b64encode(b'<svg xmlns="http://www.w3.org/2000/svg"><circle r="5"/></svg>').decode("ascii")
    assert _sanitize_icon_src(f"data:image/svg+xml;base64,{clean_svg}") == f"data:image/svg+xml;base64,{clean_svg}"

    # Unsafe schemes / scripts must be rejected
    assert _sanitize_icon_src("javascript:alert(1)") is None
    assert _sanitize_icon_src("file:///etc/passwd") is None
    assert _sanitize_icon_src("data:text/html,<script>alert(1)</script>") is None
    assert _sanitize_icon_src("https://example.com/icon with spaces.png") is None
    assert _sanitize_icon_src("https://") is None

    evil_svg = base64.b64encode(b'<svg><script>alert(1)</script></svg>').decode("ascii")
    assert _sanitize_icon_src(f"data:image/svg+xml;base64,{evil_svg}") is None
    assert _sanitize_icon_src('data:image/svg+xml,<svg onload="alert(1)"/>') is None


def test_serialize_icons_preserves_theme_sizes_and_mime_type():
    icons = [
        mcp_types.Icon(
            src="https://example.com/light.svg",
            mime_type="image/svg+xml",
            sizes=["any"],
            theme="light",
        ),
        mcp_types.Icon(
            src="https://example.com/dark.png",
            mime_type="image/png",
            sizes=["32x32", "64x64"],
            theme="dark",
        ),
        mcp_types.Icon(src="javascript:alert(1)"),
    ]

    result = _serialize_icons(icons)
    assert result == [
        {
            "src": "https://example.com/light.svg",
            "mimeType": "image/svg+xml",
            "sizes": ["any"],
            "theme": "light",
        },
        {
            "src": "https://example.com/dark.png",
            "mimeType": "image/png",
            "sizes": ["32x32", "64x64"],
            "theme": "dark",
        },
    ]


@pytest.mark.asyncio
async def test_mcp_manager_extracts_server_and_tool_icons(monkeypatch):
    server_info = mcp_types.Implementation(
        name="demo-mcp",
        title="Demo MCP",
        version="1.2.0",
        icons=[
            mcp_types.Icon(src="https://cdn.example/server-light.png", theme="light", sizes=["48x48"]),
            mcp_types.Icon(src="https://cdn.example/server-dark.png", theme="dark", sizes=["48x48"]),
        ],
    )
    tool_with_icon = mcp_types.Tool(
        name="search_docs",
        description="Search documentation",
        input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
        icons=[
            mcp_types.Icon(src="https://cdn.example/search.svg", mime_type="image/svg+xml", sizes=["any"]),
        ],
    )
    tool_without_icon = mcp_types.Tool(
        name="ping",
        description="Ping server",
        input_schema={"type": "object", "properties": {}},
    )

    async def fake_add_server(self, name, config, skip_rebuild=False, raise_on_error=True):
        session = SimpleNamespace(
            server_info=server_info,
            server_capabilities=SimpleNamespace(resources=True),
        )
        adapter = MCPServerAdapter(name, session)
        state = ServerState(SimpleNamespace(aclose=AsyncMock()), session, adapter)
        state.cached_tools = [tool_with_icon, tool_without_icon]
        state.has_list = True
        state.has_read = True
        state.server_icons = _serialize_icons(server_info.icons)
        state.server_info = {"name": "demo-mcp", "title": "Demo MCP", "version": "1.2.0", "icons": state.server_icons}
        self.servers[name] = state
        if not skip_rebuild:
            self._rebuild_state()

    monkeypatch.setattr(MCPConnectionManager, "add_server", fake_add_server)

    manager = MCPConnectionManager()
    await manager.connect_all_from_config({"Demo": {"url": "https://demo.example/mcp"}})

    tools_by_name = {t["name"]: t for t in manager.raw_tools}
    assert tools_by_name["search_docs"]["icons"] == [
        {"src": "https://cdn.example/search.svg", "mimeType": "image/svg+xml", "sizes": ["any"]}
    ]
    assert len(tools_by_name["search_docs"]["serverIcons"]) == 2
    assert "icons" not in tools_by_name["ping"]
    assert len(tools_by_name["ping"]["serverIcons"]) == 2
    assert len(tools_by_name["list_resources"]["serverIcons"]) == 2

    meta = manager.get_servers_metadata()
    assert meta["Demo"]["title"] == "Demo MCP"
    assert len(meta["Demo"]["icons"]) == 2


def test_get_mcp_tools_endpoint_returns_icons_and_servers_metadata(monkeypatch):
    async def fake_connect_all(self, config_dict, ignore_connection_errors=False):
        session = SimpleNamespace(server_info=None, server_capabilities=None)
        adapter = MCPServerAdapter("MyServer", session)
        state = ServerState(SimpleNamespace(aclose=AsyncMock()), session, adapter)
        state.cached_tools = [
            mcp_types.Tool(
                name="calc",
                description="Calculate",
                input_schema={"type": "object", "properties": {}},
                icons=[mcp_types.Icon(src="https://cdn.example/calc.png", theme="dark")],
            )
        ]
        state.server_icons = [{"src": "https://cdn.example/srv.png"}]
        state.server_info = {"name": "my-server", "version": "2.0.0", "icons": state.server_icons}
        self.servers["MyServer"] = state
        self._rebuild_state()

    monkeypatch.setattr(MCPConnectionManager, "connect_all_from_config", fake_connect_all)

    mcp_header = base64.b64encode(json.dumps({"MyServer": {"url": "https://example.com/mcp"}}).encode()).decode()
    resp = client.get("/v1/mcp/tools", headers={"x-mcp-servers": mcp_header})
    assert resp.status_code == 200
    data = resp.json()

    assert data["tools"] == [
        {
            "serverName": "MyServer",
            "name": "calc",
            "description": "Calculate",
            "parameters": {"type": "object", "properties": {}},
            "icons": [{"src": "https://cdn.example/calc.png", "theme": "dark"}],
            "serverIcons": [{"src": "https://cdn.example/srv.png"}],
        }
    ]
    assert data["servers"] == {
        "MyServer": {
            "name": "my-server",
            "version": "2.0.0",
            "icons": [{"src": "https://cdn.example/srv.png"}],
        }
    }


def test_get_mcp_tools_rejects_invalid_header():
    resp = client.get("/v1/mcp/tools", headers={"x-mcp-servers": "not-valid-base64!!!"})
    assert resp.status_code == 400
