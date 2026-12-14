#!/usr/bin/env python3
"""
MCP server shim for Reactive GNN Memory.

This is a thin stdio transport adapter. It does **not** own the graph. Instead,
every tool and resource forwards to the Reactive GNN Memory FastAPI server
(`reactive-gnn-api-server.py`) over HTTP, which holds the single in-memory
NetworkX graph (Layer 1) and orchestrates Layer 2 / Layer 3 inference.

Keeping one graph as the source of truth avoids divergence: the SessionStart
hook (layer1_watcher.py), this MCP server, curl, and any other client all
target the same FastAPI process.

Configure the backend URL with the GNN_API_URL env var (default
http://127.0.0.1:8000). If the FastAPI server is not reachable, tool calls
return an actionable error string instead of crashing the MCP transport.
"""

import asyncio
import logging
import os
import sys
from typing import Any, Dict, List, Optional

import httpx
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent, ReadResourceRequestParams

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# stdout is reserved for JSON-RPC traffic; route all diagnostics to stderr.
logging.basicConfig(level=logging.INFO, stream=sys.stderr)
logger = logging.getLogger("gnn_mcp_shim")

API_URL = os.environ.get("GNN_API_URL", "http://127.0.0.1:8000").rstrip("/")

# Same default paths used by reactive-gnn-api-server.py (resolved relative to
# its own file). We read them from the running server via /health where
# possible; for the context.md resource we mirror the server's default.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONTEXT_PATH = os.path.join(PROJECT_DIR, "context.md")

# Tool input schemas (JSON Schema). Mirrors the FastAPI request models so the
# signatures visible in the MCP client match what the server actually accepts.
_GRAPH_UPDATE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "filepath": {
            "type": "string",
            "description": "Absolute path of the modified file",
        },
        "dependencies": {
            "type": "object",
            "description": "Extracted structural dependencies (imports, classes)",
            "properties": {
                "imports": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of imported modules or symbols",
                },
                "classes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "methods": {"type": "array", "items": {"type": "string"}},
                            "inherits_from": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
            },
        },
    },
    "required": ["filepath", "dependencies"],
    "additionalProperties": False,
}

_GNN_SOLVE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "session_id": {"type": "string", "description": "Unique identifier for the current session"},
        "error_type": {"type": "string", "description": "The exception or error class thrown"},
        "message": {"type": "string", "description": "Detailed error message"},
        "triggering_file": {"type": "string", "description": "Filepath where execution crashed"},
        "stack_trace": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Ordered list of files/lines in the traceback",
        },
    },
    "required": ["session_id", "error_type", "message", "triggering_file", "stack_trace"],
    "additionalProperties": False,
}

_SESSION_CLOSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "session_id": {"type": "string", "description": "Unique identifier for the session being closed"},
        "output_path": {"type": "string", "description": "Custom file path for generated context.md", "default": "context.md"},
        "graph_path": {"type": "string", "description": "Custom file path for serialized .gnn_graph.json"},
        "compress": {"type": "boolean", "description": "Whether to compress the serialized graph with gzip"},
    },
    "required": ["session_id"],
    "additionalProperties": False,
}

# --------------------------------------------------------------------------- #
# HTTP transport
# --------------------------------------------------------------------------- #

def _client() -> httpx.AsyncClient:
    """Return a lazily-initialized singleton client bound to the backend."""
    return httpx.AsyncClient(base_url=API_URL, timeout=30.0)


async def _post(endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """POST JSON to the FastAPI server, surfacing connection errors cleanly."""
    client = _client()
    try:
        resp = await client.post(endpoint, json=payload)
    except httpx.ConnectError:
        # Don't crash the MCP transport — return an actionable error to the
        # calling agent so they know to start the FastAPI server.
        return {"error": f"FastAPI server is not running at {API_URL}. Start it with: python reactive-gnn-api-server.py"}
    except httpx.HTTPError as exc:
        return {"error": f"HTTP error contacting FastAPI server: {exc}"}
    finally:
        await client.aclose()

    try:
        return resp.json()
    except ValueError:
        return {"error": f"Non-JSON response from server (status {resp.status_code}): {resp.text[:300]}"}


async def _get(endpoint: str) -> Dict[str, Any]:
    client = _client()
    try:
        resp = await client.get(endpoint)
    except httpx.ConnectError:
        return {"error": f"FastAPI server is not running at {API_URL}. Start it with: python reactive-gnn-api-server.py"}
    except httpx.HTTPError as exc:
        return {"error": f"HTTP error contacting FastAPI server: {exc}"}
    finally:
        await client.aclose()

    try:
        return resp.json()
    except ValueError:
        return {"error": f"Non-JSON response from server (status {resp.status_code}): {resp.text[:300]}"}


# --------------------------------------------------------------------------- #
# MCP tool handlers
# --------------------------------------------------------------------------- #

async def handle_list_tools(ctx: Any, params: Any) -> Any:
    """Advertise the three tools backed by the FastAPI server."""
    from mcp.types import ListToolsResult
    return ListToolsResult(
        tools=[
            Tool(
                name="graph_update",
                description="Layer 1: update the codebase structure graph from AST parsing (forwards to POST /api/v1/graph/update).",
                inputSchema=_GRAPH_UPDATE_SCHEMA,
            ),
            Tool(
                name="gnn_solve",
                description="Layer 2: run targeted GAT inference on an error stack trace (forwards to POST /api/v1/gnn/solve).",
                inputSchema=_GNN_SOLVE_SCHEMA,
            ),
            Tool(
                name="session_close",
                description="Layer 3: trigger batch synthesis + pruning on session close (forwards to POST /api/v1/session/close).",
                inputSchema=_SESSION_CLOSE_SCHEMA,
            ),
        ]
    )


async def handle_call_tool(ctx: Any, params: Any) -> Any:
    """Dispatch a tool call to the FastAPI server.

    The lowlevel Server validates the incoming JSON against
    `CallToolRequestParams` (which has `name: str` and `arguments: dict | None`)
    and passes the resulting model to this handler.
    """
    from mcp.types import CallToolResult

    name = params.name
    args = params.arguments or {}
    logger.info("Tool call: %s args=%s", name, args)

    if name == "graph_update":
        payload = {
            "filepath": args["filepath"],
            "language": "python",
            "dependencies": args["dependencies"],
        }
        result = await _post("/api/v1/graph/update", payload)
        return CallToolResult(content=[TextContent(type="text", text=str(result))])

    if name == "gnn_solve":
        payload = {
            "session_id": args["session_id"],
            "error_type": args["error_type"],
            "message": args["message"],
            "triggering_file": args["triggering_file"],
            "stack_trace": args["stack_trace"],
        }
        result = await _post("/api/v1/gnn/solve", payload)
        # Echo the dense_context (the valuable ~400-token diagnostic) prominently.
        dense = result.get("dense_context", "") if isinstance(result, dict) else str(result)
        text = dense if dense else str(result)
        return CallToolResult(content=[TextContent(type="text", text=text)])

    if name == "session_close":
        payload: Dict[str, Any] = {
            "session_id": args["session_id"],
            "sync": True,  # want synchronous so the caller sees the result immediately
        }
        if "output_path" in args:
            payload["output_path"] = args["output_path"]
        if "graph_path" in args:
            payload["graph_path"] = args["graph_path"]
        if "compress" in args:
            payload["compress"] = args["compress"]
        result = await _post("/api/v1/session/close", payload)
        path = (
            result.get("context_file_path", DEFAULT_CONTEXT_PATH)
            if isinstance(result, dict)
            else DEFAULT_CONTEXT_PATH
        )
        return CallToolResult(
            content=[TextContent(type="text", text=f"Synthesis complete. Context saved to: {path}\n\n{result}")]
        )

    return CallToolResult(
        content=[TextContent(type="text", text=f"Unknown tool: {name}")],
        isError=True,
    )


# --------------------------------------------------------------------------- #
# MCP resource handlers (mcp://gnn/context)
# --------------------------------------------------------------------------- #

async def handle_list_resources(ctx: Any, params: Any) -> Any:
    from mcp.types import ListResourcesResult, Resource
    return ListResourcesResult(
        resources=[
            Resource(
                uri="mcp://gnn/context",
                name="gnn-context",
                description="Most recent context.md generated by Layer 3 synthesis",
                mimeType="text/markdown",
            )
        ]
    )


async def handle_read_resource(ctx: Any, params: Any) -> Any:
    from mcp.types import ReadResourceResult, TextResourceContents

    uri = params.uri
    if uri == "mcp://gnn/context":
        path = DEFAULT_CONTEXT_PATH
        if os.path.exists(path):
            with open(path, "r") as f:
                body = f.read()
        else:
            body = f"No context.md found at {path}. Run session_close to generate one."
        return ReadResourceResult(contents=[TextResourceContents(uri=uri, mimeType="text/markdown", text=body)])

    raise ValueError(f"Unknown resource URI: {uri}")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def build_server() -> Server:
    """Construct the MCP Server with its handlers attached."""
    server = Server(
        "gnn-memory",
        version="1.0.0",
        on_list_tools=handle_list_tools,
        on_call_tool=handle_call_tool,
        on_list_resources=handle_list_resources,
        on_read_resource=handle_read_resource,
    )
    return server


async def main() -> None:
    """Run the MCP server over stdio, forwarding to the FastAPI backend."""
    logger.info("gnn-memory MCP shim starting; forwarding to %s", API_URL)
    server = build_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    import anyio
    anyio.run(main, backend="asyncio")
