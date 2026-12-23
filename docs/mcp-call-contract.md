# MCP Relay — `POST /v1/mcp/call` Contract

Direct single-tool invocation endpoint that bypasses the LLM agentic loop.  
Base URL: `https://mcp-relay.ainetwork.qzz.io`

---

## Endpoint

`POST /v1/mcp/call`  
`Content-Type: application/json`

No relay API key is required for this endpoint (auth for the target MCP server is passed in `server.headers`).

---

## Request Body

### Option A — Inline server config (recommended)

```json
{
  "server": {
    "name": "search-mcp",
    "url": "https://search-mcp.ainetwork.qzz.io/mcp/sse",
    "type": "sse",
    "headers": {
      "X-API-Key": "<target-server-api-key>"
    }
  },
  "tool": "list_grok_models",
  "arguments": {},
  "timeout": 120
}
```

### Option B — Reuse `x-mcp-servers` header (same format as `GET /v1/mcp/tools`)

Header: `x-mcp-servers: <base64(JSON dict or list of servers)>`

```json
{
  "server_name": "search-mcp",
  "tool": "list_grok_models",
  "arguments": {}
}
```

- If `x-mcp-servers` contains **one** server, `server_name` can be omitted.
- If `x-mcp-servers` contains **multiple** servers, `server_name` (or `"server": "<name>"`) is required.

---

### Fields

| Field | Type | Required | Notes |
|---|---|---|---|
| `server` | `object \| string` | Yes (if no `x-mcp-servers`) | Inline server config object (`url` or `httpUrl`, optional `type`: `"http"` / `"sse"`, optional `headers`, optional `name` / `id`), or server name string when using `x-mcp-servers`. |
| `server_name` | `string` | Conditional | Alias: `serverName`. Selects server from `x-mcp-servers` when multiple are present. |
| `tool` | `string` | Yes | Alias: `name`. Exact MCP tool name (also supports `list_resources` / `read_resource` if server exposes resources). |
| `arguments` | `object` | No | Tool arguments JSON object. Defaults to `{}`. |
| `timeout` | `number` | No | Timeout in seconds (`0 < timeout <= 660`). Default: `660` (`30` for `list_resources`, `120` for `read_resource`). |

---

## Response

### Success (`200 OK`, `isError: false`)

```json
{
  "server": "search-mcp",
  "tool": "list_grok_models",
  "isError": false,
  "result": "..."
}
```

`result` is parsed JSON if the MCP tool returned valid JSON text (or `structuredContent` if present), otherwise a plain string.

### Tool-level error (`200 OK`, `isError: true`)

Returned when the MCP server connected, but the tool itself failed, timed out, or returned `isError: true`:

```json
{
  "server": "search-mcp",
  "tool": "some_tool",
  "isError": true,
  "error": "Tool 'some_tool' on search-mcp timed out after 30s."
}
```

### Transport / Validation Errors

| HTTP Status | Meaning |
|---|---|
| `400 Bad Request` | Invalid JSON, missing/empty `tool`, missing `server`/`x-mcp-servers`, non-object `arguments`, invalid `timeout`, ambiguous multi-server header, unknown `server_name`, or `stdio` transport (`command` / `type: "stdio"` is disallowed). |
| `502 Bad Gateway` | Failed to connect to or initialize the target MCP server. |
| `500 Internal Server Error` | Unexpected server-side error. |

Error body format:

```json
{
  "detail": "Missing or empty 'tool' field."
}
```

---

## Notes & Limits

- **Supported transports:** Streamable HTTP (`type: "http"` or omitted) and SSE (`type: "sse"`).
- **`stdio` is NOT supported** (rejected with `400`).
- **Connection lifecycle:** Stateless — each request connects to the target MCP server, executes `tools/call`, and closes the session before returning.
- **Built-in CORS:** Enabled (`*`, no credentials).

---

## cURL Example

```bash
curl -X POST https://mcp-relay.ainetwork.qzz.io/v1/mcp/call \
  -H "Content-Type: application/json" \
  -d '{
    "server": {
      "name": "search-mcp",
      "url": "https://search-mcp.ainetwork.qzz.io/mcp/sse",
      "type": "sse",
      "headers": {
        "X-API-Key": "<API_KEY>"
      }
    },
    "tool": "ask_deepseek",
    "arguments": {
      "message": "Latest Python release",
      "search": true
    },
    "timeout": 120
  }'
```
