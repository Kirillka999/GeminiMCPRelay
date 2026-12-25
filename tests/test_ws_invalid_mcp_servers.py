import asyncio
import base64
import uuid

import pytest

from gemini_mcp_relay.server.api import _run_background_generation
from gemini_mcp_relay.server.task_store import BufferedTask


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


async def _run(mcp_header, protocol: str = "gemini", excluded_header=None) -> BufferedTask:
    task = BufferedTask(f"task_{uuid.uuid4().hex}")
    task.is_started = True
    # Runs detached, exactly like /ws/generate does: nobody sees an exception raised here,
    # the client only ever sees what ends up in the task buffer.
    worker = asyncio.create_task(
        _run_background_generation(
            task=task,
            api_key="test-key",
            base_url="http://127.0.0.1:1",
            model_name="test-model",
            mcp_header=mcp_header,
            excluded_header=excluded_header,
            payload={},
            protocol=protocol,
        )
    )
    await asyncio.wait({worker}, timeout=5)
    assert worker.done()
    assert worker.exception() is None
    return task


@pytest.mark.asyncio
@pytest.mark.parametrize("mcp_header", ["%%%not-base64", _b64("{not json")])
async def test_invalid_mcp_servers_fails_gemini_task_instead_of_hanging(mcp_header):
    task = await _run(mcp_header)

    assert task.is_completed
    assert "Failed to parse X-MCP-Servers" in task.error
    assert len(task.chunks) == 1
    text = task.chunks[0]["candidates"][0]["content"]["parts"][0]["text"]
    assert "Failed to parse X-MCP-Servers" in text


@pytest.mark.asyncio
async def test_invalid_mcp_servers_fails_openai_task_instead_of_hanging():
    task = await _run("%%%not-base64", protocol="openai")

    assert task.is_completed
    assert "Failed to parse X-MCP-Servers" in task.error
    assert "Failed to parse X-MCP-Servers" in task.chunks[0]["error"]["message"]


@pytest.mark.asyncio
async def test_invalid_excluded_tools_type_fails_task_instead_of_hanging():
    task = await _run(None, excluded_header=_b64("5"))

    assert task.is_completed
    assert task.error
