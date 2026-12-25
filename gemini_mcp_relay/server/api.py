import os
import json
import logging
import base64
import asyncio
from urllib.parse import urlparse
import httpx
from typing import Optional
from fastapi import APIRouter, Request, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse

from google import genai
from google.genai import types

from gemini_mcp_relay.mcp_manager import MCPConnectionManager
from gemini_mcp_relay.formatters import parse_request_payload, convert_bytes_to_b64
from gemini_mcp_relay.orchestrator import generate_content_loop, stream_generate_content_loop
from gemini_mcp_relay.openai_orchestrator import (
    OpenAIUpstreamError,
    inject_openai_tools,
    openai_chat_completions_loop,
    stream_openai_chat_completions_loop,
)
from gemini_mcp_relay.server.task_store import task_store, BufferedTask, active_requests

logger = logging.getLogger(__name__)
router = APIRouter()

def _get_base_url(request: Request) -> str:
    base_url_header = request.headers.get("x-base-url")
    if not base_url_header:
        raise HTTPException(status_code=400, detail="Missing x-base-url header")
    try:
        decoded_bytes = base64.b64decode(base_url_header)
        base_url = decoded_bytes.decode("utf-8")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to decode x-base-url header: {str(e)}")
    if not base_url.strip():
        raise HTTPException(status_code=400, detail="The decoded x-base-url cannot be empty")
    return base_url.strip()

@router.get("/v1/mcp/tools")
async def list_mcp_tools(request: Request):
    """
    Returns a list of all available tools from the configured MCP servers,
    including sanitized MCP icons (SEP-973) and per-server metadata.
    """
    mcp_header = request.headers.get("x-mcp-servers")
    if not mcp_header:
        return {"tools": [], "servers": {}}

    try:
        manager, parsed_config = MCPConnectionManager.from_http_headers(mcp_header)
        try:
            await manager.connect_all_from_config(parsed_config, ignore_connection_errors=True)
            return {"tools": manager.raw_tools, "servers": manager.get_servers_metadata()}
        finally:
            await manager.close()
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching MCP tools: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def _cancel_ids(ids: list[str]) -> dict:
    results: dict[str, str] = {}
    overall = "not_found"
    for rid in ids:
        task = await task_store.get(rid)
        task_status = "not_found"
        if task is not None:
            if task.request_cancel():
                task_status = "cancelled"
            elif task.is_completed:
                task_status = "already_completed"

        reg_status = active_requests.cancel(rid)

        if task_status == "cancelled" or reg_status == "cancelled":
            status = "cancelled"
            overall = "cancelled"
        elif task_status == "already_completed" or reg_status == "already_completed":
            status = "already_completed"
            if overall == "not_found":
                overall = "already_completed"
        else:
            status = "not_found"
        results[rid] = status

    primary_id = ids[0]
    logger.info(f"🛑 Explicit cancel requested for {ids}: status={overall}")
    return {
        "cancelled": overall == "cancelled",
        "id": primary_id,
        "status": overall,
        "results": results,
    }


async def _extract_cancel_ids(request: Request, path_id: Optional[str] = None) -> list[str]:
    candidates: list[str] = []
    if path_id and path_id.strip():
        candidates.append(path_id.strip())

    for qkey in ("request_id", "task_id"):
        qval = request.query_params.get(qkey)
        if qval and qval.strip():
            candidates.append(qval.strip())

    try:
        raw_body = await request.body()
        if raw_body and raw_body.strip():
            body = json.loads(raw_body)
            if isinstance(body, dict):
                for bkey in ("request_id", "requestId", "task_id", "taskId"):
                    val = body.get(bkey)
                    if isinstance(val, str) and val.strip():
                        candidates.append(val.strip())
    except Exception:
        pass

    hdr_id = request.headers.get("x-request-id")
    if hdr_id and hdr_id.strip():
        candidates.append(hdr_id.strip())

    seen: set[str] = set()
    unique_ids: list[str] = []
    for cid in candidates:
        if cid not in seen:
            seen.add(cid)
            unique_ids.append(cid)
    return unique_ids


@router.post("/v1/mcp/cancel")
async def cancel_mcp_request(request: Request):
    """Explicitly cancel an in-flight generation/tool-execution request by request_id or task_id."""
    ids = await _extract_cancel_ids(request)
    if not ids:
        raise HTTPException(status_code=400, detail="Missing 'request_id' or 'task_id'.")
    return await _cancel_ids(ids)


@router.post("/v1/chat/requests/{request_id}/cancel")
@router.delete("/v1/chat/requests/{request_id}")
async def cancel_chat_request(request: Request, request_id: str):
    """Explicitly cancel an in-flight chat generation request by ID."""
    ids = await _extract_cancel_ids(request, path_id=request_id)
    if not ids:
        raise HTTPException(status_code=400, detail="Missing 'request_id'.")
    return await _cancel_ids(ids)

def _resolve_mcp_call_target(body: dict, mcp_header: Optional[str]) -> tuple[str, dict]:
    """Resolves (server_name, server_config) for POST /v1/mcp/call from body or X-MCP-Servers."""
    server_field = body.get("server")
    server_name_field = body.get("server_name") or body.get("serverName")

    if isinstance(server_field, dict):
        name = (
            server_field.get("id")
            or server_field.get("name")
            or (server_name_field if isinstance(server_name_field, str) else None)
            or "default"
        )
        if not (server_field.get("url") or server_field.get("httpUrl") or server_field.get("command") or server_field.get("transport")):
            raise HTTPException(status_code=400, detail="'server' must include 'url' or 'httpUrl'.")
        return str(name), server_field

    if not mcp_header:
        raise HTTPException(
            status_code=400,
            detail="Missing server configuration: provide 'server' object in JSON body or 'x-mcp-servers' header.",
        )

    _, parsed_config = MCPConnectionManager.from_http_headers(mcp_header)
    servers_map: dict[str, dict] = {}
    if isinstance(parsed_config, list):
        for item in parsed_config:
            if isinstance(item, dict):
                name = str(item.get("id") or item.get("name") or "unnamed")
                servers_map[name] = item
    elif isinstance(parsed_config, dict):
        for name, cfg in parsed_config.items():
            if isinstance(cfg, dict):
                servers_map[str(name)] = cfg

    if not servers_map:
        raise HTTPException(status_code=400, detail="'x-mcp-servers' does not contain any valid server definitions.")

    requested_name = server_field if isinstance(server_field, str) else server_name_field
    if requested_name:
        if requested_name not in servers_map:
            raise HTTPException(
                status_code=400,
                detail=f"Server '{requested_name}' not found in 'x-mcp-servers'. Available: {list(servers_map.keys())}",
            )
        return requested_name, servers_map[requested_name]

    if len(servers_map) == 1:
        only_name = next(iter(servers_map))
        return only_name, servers_map[only_name]

    raise HTTPException(
        status_code=400,
        detail=f"Multiple servers in 'x-mcp-servers'; specify 'server_name'. Available: {list(servers_map.keys())}",
    )


@router.post("/v1/mcp/call")
async def call_mcp_tool(request: Request):
    """
    Connects to a single MCP server, invokes the requested tool, and returns
    the raw result immediately without running any LLM agentic loop.
    """
    try:
        body = await request.json()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {str(e)}")

    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

    tool_name = body.get("tool") or body.get("name")
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise HTTPException(status_code=400, detail="Missing or empty 'tool' field.")
    tool_name = tool_name.strip()

    arguments = body.get("arguments")
    if arguments is None:
        arguments = {}
    elif not isinstance(arguments, dict):
        raise HTTPException(status_code=400, detail="'arguments' must be a JSON object.")

    timeout_raw = body.get("timeout")
    timeout: Optional[float] = None
    if timeout_raw is not None:
        try:
            timeout = float(timeout_raw)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="'timeout' must be a number (seconds).")
        if timeout <= 0 or timeout > 660:
            raise HTTPException(status_code=400, detail="'timeout' must be between 0 and 660 seconds.")

    server_name, server_config = _resolve_mcp_call_target(body, request.headers.get("x-mcp-servers"))
    request_id = (request.headers.get("x-request-id") or "").strip() or None
    current_task = asyncio.current_task()
    if request_id and active_requests.register(request_id, current_task) is None:
        return JSONResponse(status_code=499, content={"error": "Request cancelled", "isError": True})

    manager = MCPConnectionManager()
    try:
        await manager.add_server(server_name, server_config, skip_rebuild=False, raise_on_error=True)
        if server_name not in manager.servers:
            raise HTTPException(
                status_code=400,
                detail=f"Could not create transport for server '{server_name}'. Check 'url'/'type'.",
            )
        return await manager.call_tool_on_server(server_name, tool_name, arguments, timeout=timeout)
    except asyncio.CancelledError:
        logger.info(f"🛑 Direct /v1/mcp/call '{tool_name}' on '{server_name}' explicitly cancelled")
        return JSONResponse(status_code=499, content={"error": "Request cancelled", "isError": True})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error calling MCP tool '{tool_name}' on '{server_name}': {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if request_id:
            active_requests.unregister(request_id, current_task)
        await manager.close()


def _initialize_client_and_config(
    api_key: str,
    base_url: str,
    payload: dict,
    mcp_declarations: list,
    routed_model_ref: Optional[dict] = None,
) -> tuple:
    contents, config = parse_request_payload(payload)

    if mcp_declarations:
        mcp_tool = types.Tool(function_declarations=mcp_declarations)
        if config.tools is None:
            config.tools = []
        config.tools.append(mcp_tool)

    http_kwargs: dict = {}
    if base_url:
        http_kwargs["base_url"] = base_url
    if routed_model_ref is not None:
        async def _capture_routed_model(response: httpx.Response):
            routed = response.headers.get("x-routed-model")
            if routed:
                routed_model_ref["model"] = routed

        http_kwargs["async_client_args"] = {"event_hooks": {"response": [_capture_routed_model]}}

    http_opts = types.HttpOptions(**http_kwargs) if http_kwargs else None
    client = genai.Client(
        api_key=api_key,
        http_options=http_opts
    )
    return client, contents, config

async def handle_generate_content(model_name: str, request: Request):
    api_key = request.headers.get("x-goog-api-key")
    if not api_key:
        raise HTTPException(status_code=401, detail="Missing API Key")

    base_url = _get_base_url(request)

    mcp_header = request.headers.get("x-mcp-servers")
    excluded_header = request.headers.get("x-mcp-excluded-tools")
    request_id = (request.headers.get("x-request-id") or "").strip() or None
    current_task = asyncio.current_task()
    if request_id and active_requests.register(request_id, current_task) is None:
        return JSONResponse(status_code=499, content={"error": {"code": 499, "message": "Request cancelled"}})

    manager, parsed_config = MCPConnectionManager.from_http_headers(mcp_header, excluded_header)
    try:
        await manager.connect_all_from_config(parsed_config, ignore_connection_errors=True)

        payload = await request.json()
        client, contents, config = _initialize_client_and_config(api_key, base_url, payload, manager.mcp_declarations)

        response_obj = await generate_content_loop(client, model_name, contents, config, manager.adapters_map)
        from gemini_mcp_relay.formatters import convert_bytes_to_b64
        response_dict = response_obj.model_dump(exclude_none=True, by_alias=True)
        return convert_bytes_to_b64(response_dict)
    except asyncio.CancelledError:
        logger.info(f"🛑 GenerateContent request '{request_id}' explicitly cancelled")
        return JSONResponse(status_code=499, content={"error": {"code": 499, "message": "Request cancelled"}})
    except Exception as e:
        logger.error(f"Error during generation: {e}", exc_info=True)
        return {
            "candidates": [
                {
                    "index": 0,
                    "finishReason": "STOP",
                    "content": {
                        "role": "model",
                        "parts": [{"text": f"⚠️ **Error:** {str(e)}"}]
                    }
                }
            ]
        }
    finally:
        if request_id:
            active_requests.unregister(request_id, current_task)
        await manager.close()

async def with_heartbeat(generator, interval: float = 10.0):
    """Wraps an async generator to yield SSE comment pings (: ping\\n\\n) if no data is produced for interval seconds.
    Note: does NOT cancel `producer` on plain client disconnect so transient network drops do not kill tool loops;
    explicit cancellation cancels the `producer` task directly via ActiveRequestRegistry."""
    queue: asyncio.Queue = asyncio.Queue()
    done = object()

    async def producer():
        try:
            async for item in generator:
                await queue.put(item)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            await queue.put(e)
        finally:
            await queue.put(done)

    task = asyncio.create_task(producer())

    while True:
        try:
            item = await asyncio.wait_for(queue.get(), timeout=interval)
            if item is done:
                break
            if isinstance(item, Exception):
                raise item
            yield item
        except asyncio.TimeoutError:
            yield ": ping\n\n"

    try:
        await task
    except asyncio.CancelledError:
        pass

async def handle_stream_generate_content(model_name: str, request: Request):
    api_key = request.headers.get("x-goog-api-key")
    if not api_key:
        raise HTTPException(status_code=401, detail="Missing API Key")

    base_url = _get_base_url(request)

    mcp_header = request.headers.get("x-mcp-servers")
    excluded_header = request.headers.get("x-mcp-excluded-tools")
    request_id = (request.headers.get("x-request-id") or "").strip() or None

    payload = await request.json()

    async def event_generator():
        current_task = asyncio.current_task()
        if request_id and active_requests.register(request_id, current_task) is None:
            return
        manager, parsed_config = MCPConnectionManager.from_http_headers(mcp_header, excluded_header)
        from gemini_mcp_relay.formatters import convert_bytes_to_b64
        client = None
        routed_state: dict[str, str] = {}
        try:
            await manager.connect_all_from_config(parsed_config, ignore_connection_errors=True)
            client, contents, config = _initialize_client_and_config(
                api_key, base_url, payload, manager.mcp_declarations, routed_model_ref=routed_state
            )

            async for chunk_obj in stream_generate_content_loop(client, model_name, contents, config, manager.adapters_map):
                chunk_dict = chunk_obj.model_dump(exclude_none=True, by_alias=True)
                if routed_state.get("model") and not chunk_dict.get("modelVersion"):
                    chunk_dict["modelVersion"] = routed_state["model"]
                convert_bytes_to_b64(chunk_dict)
                yield f"data: {json.dumps(chunk_dict, ensure_ascii=False)}\n\n"
        except asyncio.CancelledError:
            logger.info(f"🛑 StreamGenerateContent request '{request_id}' explicitly cancelled")
            raise
        except Exception as e:
            logger.error(f"Error during streaming generation: {e}", exc_info=True)
            synthetic_error_chunk = {
                "candidates": [
                    {
                        "index": 0,
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [{"text": f"\n\n⚠️ **Error:** {str(e)}"}]
                        }
                    }
                ]
            }
            yield f"data: {json.dumps(synthetic_error_chunk, ensure_ascii=False)}\n\n"
            error_json = {"error": {"code": 500, "message": str(e), "status": "INTERNAL"}}
            yield f"data: {json.dumps(error_json, ensure_ascii=False)}\n\n"
        finally:
            if request_id:
                active_requests.unregister(request_id, current_task)
            if client is not None and hasattr(client.aio, "aclose"):
                try:
                    await client.aio.aclose()
                except Exception:
                    pass
            await manager.close()

    return StreamingResponse(with_heartbeat(event_generator(), interval=10.0), media_type="text/event-stream")

_shared_proxy_client: httpx.AsyncClient | None = None

_OPENAI_HOP_AND_RELAY_HEADERS = {
    "host",
    "content-length",
    "content-encoding",
    "accept-encoding",
    "connection",
    "authorization",
    "x-api-key",
    "x-goog-api-key",
    "x-base-url",
    "x-target-base-url",
    "x-base-api-key",
    "x-target-api-key",
    "x-mcp-servers",
    "x-mcp-excluded-tools",
    "x-mcp-api-key",
    "x-relay-api-key",
}


def get_proxy_client() -> httpx.AsyncClient:
    global _shared_proxy_client
    if _shared_proxy_client is None:
        _shared_proxy_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=20.0, read=480.0, write=180.0, pool=30.0)
        )
    return _shared_proxy_client


def _get_openai_base_url(request: Request) -> str:
    raw_base = request.headers.get("x-base-url")
    if raw_base and raw_base.strip():
        val = raw_base.strip()
        if val.startswith(("http://", "https://")):
            return val.rstrip("/")
        try:
            decoded = base64.b64decode(val).decode("utf-8").strip()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to decode x-base-url header: {str(e)}")
        if not decoded:
            raise HTTPException(status_code=400, detail="The decoded x-base-url cannot be empty")
        return decoded.rstrip("/")

    target_base = request.headers.get("x-target-base-url")
    if target_base and target_base.strip():
        return target_base.strip().rstrip("/")

    raise HTTPException(status_code=400, detail="Missing x-base-url header")


def _build_openai_target_url(base_url: str, full_path: str) -> str:
    clean_base = base_url.rstrip("/")
    clean_path = full_path.lstrip("/")
    parsed = urlparse(clean_base)
    base_path = parsed.path.rstrip("/")

    if base_path.endswith("/chat/completions"):
        return clean_base
    if base_path:
        return f"{clean_base}/chat/completions"
    if clean_path == "chat/completions":
        return f"{clean_base}/v1/chat/completions"
    return f"{clean_base}/{clean_path}"


def _extract_openai_api_key(request: Request) -> str:
    for hdr in ("x-target-api-key", "x-base-api-key"):
        val = request.headers.get(hdr)
        if val and val.strip():
            return val.strip()
    auth_hdr = request.headers.get("authorization") or ""
    if auth_hdr.lower().startswith("bearer "):
        token = auth_hdr[7:].strip()
        if token:
            return token
    for hdr in ("x-goog-api-key", "x-api-key"):
        val = request.headers.get(hdr)
        if val and val.strip():
            return val.strip()
    return ""


def _build_openai_upstream_headers(request: Request, api_key: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    for k, v in request.headers.items():
        if k.lower() not in _OPENAI_HOP_AND_RELAY_HEADERS:
            headers[k] = v
    headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


async def handle_openai_chat_completions(request: Request, full_path: str):
    base_url = _get_openai_base_url(request)
    target_url = _build_openai_target_url(base_url, full_path)
    api_key = _extract_openai_api_key(request)
    upstream_headers = _build_openai_upstream_headers(request, api_key)

    mcp_header = request.headers.get("x-mcp-servers")
    excluded_header = request.headers.get("x-mcp-excluded-tools")
    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")

    is_stream = bool(payload.get("stream"))
    http_client = get_proxy_client()
    request_id = (request.headers.get("x-request-id") or "").strip() or None

    if is_stream:
        async def event_generator():
            current_task = asyncio.current_task()
            if request_id and active_requests.register(request_id, current_task) is None:
                return
            manager, parsed_config = MCPConnectionManager.from_http_headers(mcp_header, excluded_header)
            try:
                await manager.connect_all_from_config(parsed_config, ignore_connection_errors=True)
                enriched_payload = inject_openai_tools(payload, manager.get_openai_tools())
                async for chunk_dict in stream_openai_chat_completions_loop(
                    http_client=http_client,
                    target_url=target_url,
                    headers=upstream_headers,
                    payload=enriched_payload,
                    adapters_map=manager.adapters_map,
                ):
                    yield f"data: {json.dumps(chunk_dict, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                logger.info(f"🛑 OpenAI streaming request '{request_id}' explicitly cancelled")
                raise
            except OpenAIUpstreamError as e:
                logger.error(f"Upstream OpenAI error: {e}", exc_info=True)
                err_payload = e.body if isinstance(e.body, dict) and "error" in e.body else {
                    "error": {"message": str(e), "type": "upstream_error", "code": e.status_code}
                }
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as e:
                logger.error(f"Error during OpenAI streaming generation: {e}", exc_info=True)
                err_payload = {"error": {"message": str(e), "type": "server_error", "code": 500}}
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                if request_id:
                    active_requests.unregister(request_id, current_task)
                await manager.close()

        return StreamingResponse(with_heartbeat(event_generator(), interval=10.0), media_type="text/event-stream")

    current_task = asyncio.current_task()
    if request_id and active_requests.register(request_id, current_task) is None:
        return JSONResponse(status_code=499, content={"error": {"message": "Request cancelled", "type": "cancelled", "code": 499}})

    manager, parsed_config = MCPConnectionManager.from_http_headers(mcp_header, excluded_header)
    try:
        await manager.connect_all_from_config(parsed_config, ignore_connection_errors=True)
        enriched_payload = inject_openai_tools(payload, manager.get_openai_tools())
        status_code, resp_data, resp_headers = await openai_chat_completions_loop(
            http_client=http_client,
            target_url=target_url,
            headers=upstream_headers,
            payload=enriched_payload,
            adapters_map=manager.adapters_map,
        )
        safe_headers = {
            k: v for k, v in resp_headers.items()
            if k.lower() in ("x-routed-model", "x-routed-proxy", "retry-after")
        }
        return JSONResponse(status_code=status_code, content=resp_data, headers=safe_headers)
    except asyncio.CancelledError:
        logger.info(f"🛑 OpenAI non-streaming request '{request_id}' explicitly cancelled")
        return JSONResponse(
            status_code=499,
            content={"error": {"message": "Request cancelled", "type": "cancelled", "code": 499}},
        )
    except Exception as e:
        logger.error(f"Error during OpenAI generation: {e}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": {"message": str(e), "type": "server_error", "code": 500}},
        )
    finally:
        if request_id:
            active_requests.unregister(request_id, current_task)
        await manager.close()

@router.on_event("shutdown")
async def shutdown_event():
    global _shared_proxy_client
    if _shared_proxy_client is not None:
        await _shared_proxy_client.aclose()
        _shared_proxy_client = None

async def transparent_proxy(request: Request, full_path: str):
    target_base = _get_base_url(request).rstrip("/")
    clean_path = full_path.lstrip("/")
    for prefix in ("/v1beta", "/v1"):
        if target_base.endswith(prefix) and clean_path.startswith(prefix.lstrip("/") + "/"):
            clean_path = clean_path[len(prefix.lstrip("/")) + 1:]
            break
    target_url = f"{target_base}/{clean_path}" if clean_path else target_base

    query_params = request.url.query
    if query_params:
        target_url += f"?{query_params}"

    headers = {}
    for k, v in request.headers.items():
        kl = k.lower()
        if kl not in ("host", "content-length", "x-base-url", "x-target-base-url", "x-mcp-servers", "x-mcp-excluded-tools", "x-mcp-api-key", "x-relay-api-key"):
            headers[k] = v
            
    body = await request.body()
    
    client = get_proxy_client()
    resp = None
    try:
        req = client.build_request(
            method=request.method,
            url=target_url,
            headers=headers,
            content=body
        )
        resp = await client.send(req, stream=True)
        
        resp_headers = dict(resp.headers)
        resp_headers.pop("content-encoding", None)
        resp_headers.pop("content-length", None)
        
        async def response_generator():
            try:
                async for chunk in resp.aiter_bytes():
                    yield chunk
            finally:
                await resp.aclose()
            
        return StreamingResponse(
            response_generator(),
            status_code=resp.status_code,
            headers=resp_headers
        )
    except Exception as e:
        if resp is not None:
            await resp.aclose()
        logger.error(f"Failed to send proxy request: {e}", exc_info=True)
        if isinstance(e, HTTPException):
            raise
        raise HTTPException(status_code=502, detail=f"Bad Gateway: {str(e)}")

async def _run_background_generation(
    task: BufferedTask,
    api_key: str,
    base_url: str,
    model_name: str,
    mcp_header: Optional[str],
    excluded_header: Optional[str],
    payload: dict,
    protocol: str = "gemini",
    request_id: Optional[str] = None,
):
    """Executes the AI model and tool calling in background, writing chunks to the task buffer."""
    manager = None
    client = None
    routed_state: dict[str, str] = {}
    current_task = asyncio.current_task()
    if current_task is not None and task.worker_task is None:
        task.worker_task = current_task
    try:
        if task.cancelled:
            task.complete()
            return
        # Must stay inside the try: this runs detached, so an exception escaping from here would
        # leave the task incomplete and the client waiting forever.
        manager, parsed_config = MCPConnectionManager.from_http_headers(mcp_header or "", excluded_header or "")
        await manager.connect_all_from_config(parsed_config, ignore_connection_errors=True)
        if protocol == "openai":
            target_url = _build_openai_target_url(base_url, "v1/chat/completions")
            upstream_headers = {"Content-Type": "application/json"}
            if api_key:
                upstream_headers["Authorization"] = f"Bearer {api_key}"
            openai_payload = dict(payload)
            if model_name and not openai_payload.get("model"):
                openai_payload["model"] = model_name
            enriched_payload = inject_openai_tools(openai_payload, manager.get_openai_tools())
            async for chunk_dict in stream_openai_chat_completions_loop(
                http_client=get_proxy_client(),
                target_url=target_url,
                headers=upstream_headers,
                payload=enriched_payload,
                adapters_map=manager.adapters_map,
                stop_event=task.stop_event,
            ):
                task.add_chunk(chunk_dict)
        else:
            client, contents, config = _initialize_client_and_config(
                api_key, base_url, payload, manager.mcp_declarations, routed_model_ref=routed_state
            )

            async for chunk_obj in stream_generate_content_loop(
                client, model_name, contents, config, manager.adapters_map, stop_event=task.stop_event
            ):
                chunk_dict = chunk_obj.model_dump(exclude_none=True, by_alias=True)
                if routed_state.get("model") and not chunk_dict.get("modelVersion"):
                    chunk_dict["modelVersion"] = routed_state["model"]
                convert_bytes_to_b64(chunk_dict)
                task.add_chunk(chunk_dict)

        if len(task.chunks) == 0 and not task.steered and not task.cancelled:
            raise RuntimeError("Upstream model returned an empty response.")

        task.complete()
        if task.cancelled:
            logger.info(f"🛑 [TaskStore] Task '{task.task_id}' cancelled explicitly ({len(task.chunks)} chunks cached)")
        elif task.steered:
            logger.info(f"🛑 [TaskStore] Task '{task.task_id}' stopped gracefully at boundary ({len(task.chunks)} chunks cached)")
        else:
            logger.info(f"✅ [TaskStore] Task '{task.task_id}' finished successfully ({len(task.chunks)} chunks cached)")
    except asyncio.CancelledError:
        logger.info(f"🛑 [TaskStore] Task '{task.task_id}' cancelled explicitly during execution")
        task.cancelled = True
        task.complete()
    except Exception as e:
        if task.cancelled:
            logger.info(f"🛑 [TaskStore] Task '{task.task_id}' ended during cancel: {e}")
            task.complete()
            return
        if task.steered:
            logger.info(f"🛑 [TaskStore] Task '{task.task_id}' ended during steer: {e}")
            task.complete()
            return
        logger.error(f"❌ [TaskStore] Task '{task.task_id}' failed: {e}", exc_info=True)
        err_msg = str(e)
        if protocol == "openai":
            synthetic_error_chunk = {
                "error": {"message": err_msg, "type": "server_error", "code": 500}
            }
        else:
            synthetic_error_chunk = {
                "candidates": [
                    {
                        "index": 0,
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [{"text": f"\n\n⚠️ **Error:** {err_msg}"}]
                        }
                    }
                ]
            }
        task.add_chunk(synthetic_error_chunk)
        task.fail(err_msg)
    finally:
        if request_id and request_id != task.task_id:
            active_requests.unregister(request_id, current_task)
        active_requests.unregister(task.task_id, current_task)
        if client is not None and hasattr(client.aio, "aclose"):
            try:
                await client.aio.aclose()
            except Exception:
                pass
        if manager is not None:
            await manager.close()


@router.websocket("/ws/generate")
async def websocket_generate(websocket: WebSocket):
    """
    WebSocket generation endpoint with resilient reconnection and 1-hour buffer preservation.
    Even if the client disconnects, generation proceeds in the background. Client can reconnect
    with the same task_id / turn_id and resume receiving buffered chunks.
    """
    await websocket.accept()
    logger.info("🔌 WebSocket client connected to /ws/generate")

    task_id = "unknown"
    try:
        # 1. Read initial initiation message
        init_data = await websocket.receive_json()
        action = init_data.get("action", "start")
        task_id = init_data.get("task_id") or init_data.get("turn_id")

        if not task_id:
            await websocket.send_json({"type": "error", "message": "Missing 'task_id' or 'turn_id'"})
            await websocket.close(code=1008)
            return

        if action == "resume":
            task = await task_store.get(task_id)
            if task is None:
                await websocket.send_json({
                    "type": "error",
                    "code": "task_not_found",
                    "message": f"Task '{task_id}' not found on relay (it may have expired or the relay restarted).",
                })
                await websocket.close(code=1008)
                return
        else:
            task = await task_store.get_or_create(task_id)

        if action == "start" and not task.is_started and len(task.chunks) == 0 and not task.is_completed:
            # New task: extract parameters and launch background worker
            api_key = init_data.get("api_key")
            base_url = init_data.get("base_url") or "https://universal-gateway.ainetwork.qzz.io"
            model_name = init_data.get("model_name", "gemini-smartest")
            mcp_header = init_data.get("mcp_servers")
            excluded_header = init_data.get("mcp_excluded_tools")
            payload = init_data.get("payload", {})
            protocol = init_data.get("protocol") or init_data.get("provider_type") or "gemini"
            request_id = init_data.get("request_id")

            if not api_key and protocol != "openai":
                await websocket.send_json({"type": "error", "message": "Missing 'api_key'"})
                await websocket.close(code=1008)
                return

            if (
                task.cancelled
                or active_requests.is_cancelled(task_id)
                or (request_id and active_requests.is_cancelled(request_id))
            ):
                task.cancelled = True
                task.complete()
            else:
                task.is_started = True
                # Start detached background execution (never cancelled on plain WS disconnect)
                worker = asyncio.create_task(
                    _run_background_generation(
                        task=task,
                        api_key=api_key or "",
                        base_url=base_url,
                        model_name=model_name,
                        mcp_header=mcp_header,
                        excluded_header=excluded_header,
                        payload=payload,
                        protocol=protocol,
                        request_id=request_id,
                    )
                )
                task.worker_task = worker
                active_requests.register(task_id, worker)
                if request_id and request_id != task_id:
                    active_requests.register(request_id, worker)

        # 2. Concurrently stream chunks to client while listening for ACK / ping messages
        last_sent_index = int(init_data.get("resume_from_index", 0))
        support_batch = bool(init_data.get("support_batch", False))
        BATCH_SIZE = 500

        async def send_stream():
            nonlocal last_sent_index
            while True:
                # Send all newly available chunks (batching backlog when supported by client)
                while last_sent_index < len(task.chunks):
                    remaining = len(task.chunks) - last_sent_index
                    if support_batch and remaining > 1:
                        end_index = min(len(task.chunks), last_sent_index + BATCH_SIZE)
                        batch_items = []
                        for idx in range(last_sent_index, end_index):
                            chunk = task.chunks[idx]
                            entry = {
                                "index": idx,
                                "data": chunk,
                            }
                            chunk_model = chunk.get("modelVersion") or chunk.get("model") if isinstance(chunk, dict) else None
                            if chunk_model:
                                entry["model"] = chunk_model
                            batch_items.append(entry)
                        await websocket.send_json({
                            "type": "batch",
                            "task_id": task_id,
                            "chunks": batch_items,
                            "has_more": end_index < len(task.chunks),
                        })
                        last_sent_index = end_index
                    else:
                        chunk = task.chunks[last_sent_index]
                        ws_event = {
                            "type": "chunk",
                            "task_id": task_id,
                            "index": last_sent_index,
                            "data": chunk,
                        }
                        chunk_model = chunk.get("modelVersion") or chunk.get("model") if isinstance(chunk, dict) else None
                        if chunk_model:
                            ws_event["model"] = chunk_model
                        await websocket.send_json(ws_event)
                        last_sent_index += 1

                if task.is_completed and last_sent_index >= len(task.chunks):
                    done_payload = {
                        "type": "done",
                        "task_id": task_id,
                        "total_chunks": len(task.chunks),
                        "error": task.error
                    }
                    if task.cancelled:
                        done_payload["stopped_reason"] = "cancelled"
                    elif task.steered:
                        done_payload["stopped_reason"] = "steered"
                    await websocket.send_json(done_payload)
                    # Keep sender alive waiting for final ack
                    while not task.is_acked_by_client:
                        await asyncio.sleep(0.1)
                    break

                # Wait for next chunk event or completion
                await task.update_event.wait()

        # Start sender task
        sender_task = asyncio.create_task(send_stream())

        # Let receiver listen until client sends final ACK or disconnects
        try:
            # Reset client ack on new session/reconnection
            task.is_acked_by_client = False
            while not task.is_acked_by_client:
                msg = await websocket.receive_json()
                msg_type = msg.get("type") or msg.get("action")
                if msg_type == "ack":
                    chunk_idx = msg.get("index")
                    final = msg.get("final", False)
                    task.acknowledge(chunk_idx, final=final)
                    if final:
                        logger.info(f"💌 [TaskStore] Final ACK received from client for task '{task_id}'")
                        break
                elif msg_type in ("steer", "stop_graceful"):
                    if not task.is_completed:
                        task.request_stop(steered=True)
                        logger.info(f"🛑 [TaskStore] Graceful steer requested for task '{task_id}'")
                        await websocket.send_json({"type": "steering", "task_id": task_id})
                elif msg_type == "cancel":
                    if not task.is_completed:
                        task.request_cancel()
                        logger.info(f"🛑 [TaskStore] Explicit cancel requested over WS for task '{task_id}'")
                        await websocket.send_json({"type": "cancelling", "task_id": task_id})
                elif msg_type == "ping":
                    await websocket.send_json({"type": "pong"})
            
            # Allow sender task to finish gracefully
            await asyncio.wait_for(sender_task, timeout=2.0)
        except (WebSocketDisconnect, asyncio.CancelledError, asyncio.TimeoutError):
            pass
        finally:
            sender_task.cancel()

    except WebSocketDisconnect:
        logger.info(f"🔌 WebSocket disconnected for task '{task_id}'. Task continues running in background for 1 hour.")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)


@router.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_gateway(request: Request, full_path: str):
    """
    Catch-all router that intercepts generation endpoints and transparently proxies everything else.
    """
    if request.method == "POST":
        if full_path.endswith(":generateContent"):
            model_name = full_path.split("/")[-1].split(":")[0]
            return await handle_generate_content(model_name, request)

        elif full_path.endswith(":streamGenerateContent"):
            model_name = full_path.split("/")[-1].split(":")[0]
            return await handle_stream_generate_content(model_name, request)

        elif full_path == "chat/completions" or full_path.endswith("/chat/completions"):
            return await handle_openai_chat_completions(request, full_path)

    return await transparent_proxy(request, full_path)
