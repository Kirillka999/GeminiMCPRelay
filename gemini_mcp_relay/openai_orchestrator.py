import asyncio
import codecs
import json
import logging
import time
import uuid
from typing import Any, AsyncIterator

import httpx
from google.genai import types

from gemini_mcp_relay.orchestrator import _anext_or_stop, execute_single_tool

logger = logging.getLogger(__name__)


class OpenAIUpstreamError(Exception):
    def __init__(self, status_code: int, body: Any, headers: dict | None = None):
        self.status_code = status_code
        self.body = body
        self.headers = headers or {}
        msg = str(body)
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                msg = str(err["message"])
            elif err:
                msg = str(err)
        super().__init__(msg)


def inject_openai_tools(payload: dict, mcp_tools: list[dict]) -> dict:
    """
    Injects MCP tool schemas into an OpenAI Chat Completions request payload.
    Preserves any client-supplied tools and avoids adding an empty `tools` array.
    """
    if not mcp_tools:
        return payload

    updated = dict(payload)
    existing = list(updated.get("tools") or [])
    existing_names = {
        t.get("function", {}).get("name")
        for t in existing
        if isinstance(t, dict) and t.get("type") == "function"
    }

    for tool in mcp_tools:
        fn_name = tool.get("function", {}).get("name")
        if fn_name and fn_name not in existing_names:
            existing.append(tool)
            existing_names.add(fn_name)

    if existing:
        updated["tools"] = existing
    return updated


def _parse_tool_args(raw_args: Any) -> tuple[dict, str | None]:
    if raw_args is None:
        return {}, None
    if isinstance(raw_args, dict):
        return raw_args, None
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}, None
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed, None
            return {"value": parsed}, None
        except json.JSONDecodeError as e:
            return {}, str(e)
    return {"value": raw_args}, None


async def _execute_openai_tool_call(
    idx: int,
    tc: dict,
    adapters_map: dict,
    interceptor=None,
) -> tuple[int, dict, dict, dict]:
    tc_id = tc.get("id") or f"call_{uuid.uuid4().hex[:24]}"
    fn = tc.get("function") or {}
    fn_name = fn.get("name") or ""
    raw_args = fn.get("arguments")

    args_dict, parse_err = _parse_tool_args(raw_args)
    if parse_err is not None:
        response_dict = {"error": f"Invalid JSON arguments for tool '{fn_name}': {parse_err}"}
    else:
        fc = types.FunctionCall(id=tc_id, name=fn_name, args=args_dict)
        part = await execute_single_tool(fc, adapters_map, {}, interceptor=interceptor)
        response_dict = dict(part.function_response.response or {}) if part.function_response else {"error": "Empty tool response"}

    tool_msg = {
        "role": "tool",
        "tool_call_id": tc_id,
        "name": fn_name,
        "content": json.dumps(response_dict, ensure_ascii=False),
    }
    meta = {"id": tc_id, "name": fn_name, "args": args_dict}
    return idx, meta, response_dict, tool_msg


def _parse_error_response(resp: httpx.Response, raw_bytes: bytes) -> dict:
    try:
        parsed = json.loads(raw_bytes)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    return {
        "error": {
            "message": text or f"Upstream returned HTTP {resp.status_code}",
            "type": "upstream_error",
            "code": resp.status_code,
        }
    }


def _is_openai_message_meaningful(message: dict) -> bool:
    """
    Return True if an OpenAI message or stream delta contains non-whitespace text or non-text payload.
    OpenAI counterpart of `_is_part_meaningful`: reasoning counts as output there too.
    """
    for key in ("content", "reasoning_content", "reasoning", "thought", "refusal"):
        value = message.get(key)
        if value.strip() if isinstance(value, str) else value:
            return True
    return any(message.get(key) for key in ("tool_calls", "function_call", "images", "audio"))


async def openai_chat_completions_loop(
    http_client: httpx.AsyncClient,
    target_url: str,
    headers: dict,
    payload: dict,
    adapters_map: dict,
    interceptor=None,
    max_turns: int | None = None,
) -> tuple[int, dict, dict]:
    """
    Executes the non-streaming OpenAI Chat Completions tool-calling loop.
    Returns (status_code, response_json, response_headers).
    """
    working_payload = dict(payload)
    working_payload["stream"] = False
    messages = list(working_payload.get("messages") or [])
    retry_count = 0
    max_retries = 5

    turn = 0
    while max_turns is None or turn < max_turns:
        turn += 1
        working_payload["messages"] = messages
        resp = await http_client.post(target_url, headers=headers, json=working_payload)
        raw_bytes = await resp.aread()

        if resp.status_code >= 400:
            return resp.status_code, _parse_error_response(resp, raw_bytes), dict(resp.headers)

        try:
            data = json.loads(raw_bytes)
        except json.JSONDecodeError:
            return 502, {
                "error": {
                    "message": f"Invalid JSON from upstream: {raw_bytes[:200]!r}",
                    "type": "upstream_error",
                    "code": 502,
                }
            }, dict(resp.headers)

        choices = data.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}

        # Same empty response workaround as in the Gemini loop
        if not _is_openai_message_meaningful(message):
            # An error reported with HTTP 200 is not an empty response: pass it on as is
            if data.get("error") or (choices and choices[0].get("error")):
                return resp.status_code, data, dict(resp.headers)
            if retry_count < max_retries:
                retry_count += 1
                turn -= 1
                logger.warning(f"Empty response received from OpenAI-compatible API. Retrying ({retry_count}/{max_retries})...")
                continue
            logger.error("Max retries reached for empty response workaround (OpenAI).")
            return 200, {
                "id": data.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": data.get("created") or int(time.time()),
                "model": data.get("model") or working_payload.get("model", ""),
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": f"⚠️ **Error generating response:** Upstream model returned an empty response after {max_retries} retries.",
                    },
                    "finish_reason": "stop",
                }],
            }, dict(resp.headers)

        retry_count = 0

        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            return resp.status_code, data, dict(resp.headers)

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": message.get("content"),
            "tool_calls": tool_calls,
        }
        if message.get("reasoning_content"):
            assistant_msg["reasoning_content"] = message["reasoning_content"]
        messages.append(assistant_msg)

        results = await asyncio.gather(*(
            _execute_openai_tool_call(i, tc, adapters_map, interceptor)
            for i, tc in enumerate(tool_calls)
        ))
        for _idx, _meta, _resp_dict, tool_msg in sorted(results, key=lambda x: x[0]):
            messages.append(tool_msg)

    return 200, {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": working_payload.get("model", ""),
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "⚠️ **Error:** Max tool-calling turns reached."},
            "finish_reason": "stop",
        }],
    }, {}


async def stream_openai_chat_completions_loop(
    http_client: httpx.AsyncClient,
    target_url: str,
    headers: dict,
    payload: dict,
    adapters_map: dict,
    interceptor=None,
    max_turns: int | None = None,
    stop_event: asyncio.Event | None = None,
) -> AsyncIterator[dict]:
    """
    Executes the streaming OpenAI Chat Completions tool-calling loop.
    Yields OpenAI `chat.completion.chunk` dicts (with `mcp_events` for tool calls/results).
    When `stop_event` is set, stops streaming text (or waits for in-flight tool calls in the
    current turn to finish and emit their results), then exits before the next model request.
    """
    working_payload = dict(payload)
    working_payload["stream"] = True
    messages = list(working_payload.get("messages") or [])
    fallback_stream_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    last_model = str(working_payload.get("model") or "")
    retry_count = 0
    max_retries = 5

    turn = 0
    while max_turns is None or turn < max_turns:
        if stop_event and stop_event.is_set():
            return

        turn += 1
        working_payload["messages"] = messages

        turn_text = ""
        turn_reasoning = ""
        turn_has_reasoning_content = False
        turn_tool_calls: dict[int, dict[str, Any]] = {}
        turn_finish_reason: str | None = None
        turn_stream_id = fallback_stream_id
        turn_created = int(time.time())
        emitted_finish = False
        # Leading empty chunks are held back until the turn proves to be non-empty: an empty turn
        # is retried, which is impossible once something has been sent to the client.
        held_chunks: list[dict] = []
        has_meaningful_output = False

        req = http_client.build_request("POST", target_url, headers=headers, json=working_payload)
        resp = await http_client.send(req, stream=True)
        try:
            if resp.status_code >= 400:
                raw_err = await resp.aread()
                raise OpenAIUpstreamError(resp.status_code, _parse_error_response(resp, raw_err), dict(resp.headers))

            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            buffer = ""
            saw_done = False

            def _process_sse_line(raw_line: str) -> dict | None:
                nonlocal turn_stream_id, turn_created, last_model, turn_text, turn_reasoning
                nonlocal turn_has_reasoning_content, turn_finish_reason, emitted_finish, saw_done
                nonlocal has_meaningful_output
                line = raw_line.strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    return None
                data_str = line[5:].strip()
                if not data_str:
                    return None
                if data_str == "[DONE]":
                    saw_done = True
                    return None

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    return None

                if not isinstance(chunk, dict):
                    return None

                if chunk.get("error") and not chunk.get("choices"):
                    raise OpenAIUpstreamError(502, chunk)

                if chunk.get("id"):
                    turn_stream_id = chunk["id"]
                if chunk.get("created"):
                    turn_created = chunk["created"]
                if chunk.get("model"):
                    last_model = chunk["model"]

                choices = chunk.get("choices") or []
                if not choices:
                    if chunk.get("usage") and not turn_tool_calls:
                        return chunk
                    return None

                choice = choices[0]
                delta = choice.get("delta") or {}
                finish_reason = choice.get("finish_reason")

                if not has_meaningful_output:
                    # An error inside a regular chunk is not an empty response: the client must see it
                    has_meaningful_output = bool(
                        chunk.get("error") or choice.get("error")
                    ) or _is_openai_message_meaningful(delta)

                if isinstance(delta.get("content"), str):
                    turn_text += delta["content"]

                if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
                    turn_reasoning += delta["reasoning_content"]
                    turn_has_reasoning_content = True
                elif isinstance(delta.get("reasoning"), str) and delta["reasoning"]:
                    turn_reasoning += delta["reasoning"]

                if isinstance(delta.get("tool_calls"), list):
                    for tc_delta in delta["tool_calls"]:
                        if not isinstance(tc_delta, dict):
                            continue
                        idx = int(tc_delta.get("index", 0))
                        entry = turn_tool_calls.setdefault(
                            idx,
                            {
                                "id": "",
                                "type": tc_delta.get("type") or "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc_delta.get("id"):
                            entry["id"] = tc_delta["id"]
                        if tc_delta.get("type"):
                            entry["type"] = tc_delta["type"]
                        fn_delta = tc_delta.get("function") or {}
                        if fn_delta.get("name"):
                            entry["function"]["name"] += fn_delta["name"]
                        if fn_delta.get("arguments"):
                            entry["function"]["arguments"] += fn_delta["arguments"]

                if finish_reason:
                    turn_finish_reason = finish_reason

                fwd_delta = {k: v for k, v in delta.items() if k != "tool_calls"}
                suppress_finish = bool(turn_tool_calls) or finish_reason == "tool_calls"
                fwd_finish = None if suppress_finish else finish_reason

                if fwd_delta or fwd_finish is not None or (chunk.get("usage") and not turn_tool_calls):
                    fwd_chunk = dict(chunk)
                    fwd_choice = dict(choice)
                    fwd_choice["delta"] = fwd_delta
                    fwd_choice["finish_reason"] = fwd_finish
                    fwd_chunk["choices"] = [fwd_choice]
                    if turn_tool_calls:
                        fwd_chunk.pop("usage", None)
                    if fwd_finish is not None:
                        emitted_finish = True
                    return fwd_chunk
                return None

            bytes_iter = resp.aiter_bytes().__aiter__()
            stopped_mid_text = False
            while True:
                effective_stop = None if turn_tool_calls else stop_event
                has_item, raw_chunk = await _anext_or_stop(bytes_iter, effective_stop)
                if not has_item:
                    if stop_event and stop_event.is_set() and not turn_tool_calls:
                        stopped_mid_text = True
                    break
                buffer += decoder.decode(raw_chunk)
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    fwd = _process_sse_line(line)
                    if fwd is not None:
                        held_chunks.append(fwd)
                    if has_meaningful_output:
                        for held_chunk in held_chunks:
                            yield held_chunk
                        held_chunks.clear()
                    if saw_done:
                        break
                    if stop_event and stop_event.is_set() and not turn_tool_calls:
                        stopped_mid_text = True
                        break
                if saw_done or stopped_mid_text:
                    break

            if not saw_done and not stopped_mid_text:
                buffer += decoder.decode(b"", final=True)
                if buffer.strip():
                    fwd = _process_sse_line(buffer)
                    if fwd is not None:
                        held_chunks.append(fwd)
        finally:
            await resp.aclose()

        stopped = stopped_mid_text or bool(stop_event and stop_event.is_set() and not turn_tool_calls)

        # Same empty response workaround as in the Gemini loop
        if not has_meaningful_output and not stopped:
            if retry_count < max_retries:
                retry_count += 1
                turn -= 1
                logger.warning(f"Empty response received from OpenAI-compatible API in stream. Retrying ({retry_count}/{max_retries})...")
                continue
            logger.error("Max retries reached for empty response workaround in stream (OpenAI).")
            yield {
                "id": turn_stream_id,
                "object": "chat.completion.chunk",
                "created": turn_created,
                "model": last_model,
                "choices": [{
                    "index": 0,
                    "delta": {"content": f"\n\n⚠️ **Error generating response:** Upstream model returned an empty response after {max_retries} retries."},
                    "finish_reason": "stop",
                }],
            }
            return

        retry_count = 0

        for held_chunk in held_chunks:
            yield held_chunk

        if stopped:
            if not emitted_finish:
                yield {
                    "id": turn_stream_id,
                    "object": "chat.completion.chunk",
                    "created": turn_created,
                    "model": last_model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            return

        if not turn_tool_calls:
            if not emitted_finish:
                yield {
                    "id": turn_stream_id,
                    "object": "chat.completion.chunk",
                    "created": turn_created,
                    "model": last_model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": turn_finish_reason or "stop"}],
                }
            return

        ordered_tool_calls = []
        tool_call_events = []
        for idx in sorted(turn_tool_calls.keys()):
            tc = turn_tool_calls[idx]
            if not tc["id"]:
                tc["id"] = f"call_{uuid.uuid4().hex[:24]}"
            ordered_tool_calls.append(tc)
            args_obj, _ = _parse_tool_args(tc["function"]["arguments"])
            tool_call_events.append({
                "type": "tool_call",
                "id": tc["id"],
                "name": tc["function"]["name"],
                "args": args_obj,
            })

        yield {
            "id": turn_stream_id,
            "object": "chat.completion.chunk",
            "created": turn_created,
            "model": last_model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
            "mcp_events": tool_call_events,
        }

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": turn_text if turn_text else None,
            "tool_calls": ordered_tool_calls,
        }
        if turn_has_reasoning_content and turn_reasoning:
            assistant_msg["reasoning_content"] = turn_reasoning
        messages.append(assistant_msg)

        tasks = [
            asyncio.create_task(_execute_openai_tool_call(i, tc, adapters_map, interceptor))
            for i, tc in enumerate(ordered_tool_calls)
        ]
        tool_results_by_idx: dict[int, dict] = {}
        try:
            for fut in asyncio.as_completed(tasks):
                idx, meta, resp_dict, tool_msg = await fut
                tool_results_by_idx[idx] = tool_msg
                yield {
                    "id": turn_stream_id,
                    "object": "chat.completion.chunk",
                    "created": turn_created,
                    "model": last_model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                    "mcp_events": [{
                        "type": "tool_result",
                        "id": meta["id"],
                        "name": meta["name"],
                        "response": resp_dict,
                    }],
                }
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        if stop_event and stop_event.is_set():
            yield {
                "id": turn_stream_id,
                "object": "chat.completion.chunk",
                "created": turn_created,
                "model": last_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            return

        for idx in sorted(tool_results_by_idx.keys()):
            messages.append(tool_results_by_idx[idx])

    yield {
        "id": fallback_stream_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": last_model,
        "choices": [{
            "index": 0,
            "delta": {"content": "\n\n⚠️ **Error:** Max tool-calling turns reached."},
            "finish_reason": "stop",
        }],
    }
