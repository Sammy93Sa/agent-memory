"""
MCP Server — Model Context Protocol server for the multi-agent memory system.

Exposes memory search, store, stats, and context tools over stdio transport.
Designed for use as a Claude Code MCP plugin.

Works with both major versions of the `mcp` package: v1 registers handlers
with decorators, v2 passes them to the Server constructor. The tools
themselves live in plugin/memory_tools.py.
"""

import os
import sys
from pathlib import Path

# Resolve paths from this file, not CLAUDE_PLUGIN_ROOT: Claude Code sets that to
# the plugin's root (the repo root here), which is not this directory.
PLUGIN_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PLUGIN_ROOT.parent
for p in [str(PLUGIN_ROOT), str(REPO_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from src.memory.store import MemoryStore
from memory_tools import TOOLS, ToolError, call_tool

SERVER_NAME = "agent-memory"

# Shared memory store instance
_store: MemoryStore | None = None


def get_store() -> MemoryStore:
    global _store
    if _store is None:
        data_dir = Path(os.environ.get("AGENT_MEMORY_DATA", os.environ.get("CLAUDE_PLUGIN_DATA", REPO_ROOT / "data")))
        data_dir.mkdir(parents=True, exist_ok=True)
        _store = MemoryStore(
            sqlite_path=str(data_dir / "memory.db"),
            chroma_path=None,  # FTS5 only for plugin — no ChromaDB dependency
        )
    return _store


def _tool_list() -> list[types.Tool]:
    # model_validate with camelCase keys works on both SDK versions.
    return [types.Tool.model_validate(t) for t in TOOLS]


def _run(name: str, arguments: dict | None) -> tuple[str, bool]:
    """Run a tool; return (text, is_error)."""
    try:
        return call_tool(get_store(), name, arguments), False
    except ToolError as e:
        return str(e), True


def _text(text: str) -> types.TextContent:
    return types.TextContent(type="text", text=text)


def build_server() -> Server:
    if hasattr(Server, "list_tools"):
        # mcp v1: decorator API.
        app = Server(SERVER_NAME)

        @app.list_tools()
        async def list_tools() -> list[types.Tool]:
            return _tool_list()

        @app.call_tool()
        async def handle_call(name: str, arguments: dict) -> list[types.TextContent]:
            text, is_error = _run(name, arguments)
            if is_error:
                raise ValueError(text)  # v1 turns this into an isError result
            return [_text(text)]

        return app

    # mcp v2: handlers passed to the constructor.
    async def on_list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=_tool_list())

    async def on_call_tool(ctx, params) -> types.CallToolResult:
        text, is_error = _run(params.name, params.arguments)
        return types.CallToolResult(content=[_text(text)], is_error=is_error)

    return Server(SERVER_NAME, on_list_tools=on_list_tools, on_call_tool=on_call_tool)


async def main():
    app = build_server()
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
