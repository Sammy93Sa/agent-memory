"""End-to-end test: start plugin/mcp_server.py and call its tools over stdio."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parent.parent / "plugin" / "mcp_server.py"


def _is_error(result) -> bool:
    return bool(getattr(result, "is_error", getattr(result, "isError", False)))


async def _session_calls(data_dir: str, cwd: str):
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        cwd=cwd,
        env={**os.environ, "AGENT_MEMORY_DATA": data_dir},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            out = {"tools": [t.name for t in (await session.list_tools()).tools]}

            stored = await session.call_tool("memory_store", {
                "title": "Auth uses JWT",
                "narrative": "Found JWT auth in the middleware",
                "facts": ["tokens expire in 1h"],
                "project": "demo",
            })
            out["store"] = (json.loads(stored.content[0].text), _is_error(stored))

            found = await session.call_tool("memory_search", {"query": "JWT", "project": "demo"})
            out["search"] = [o["title"] for o in json.loads(found.content[0].text)]

            stats = await session.call_tool("memory_stats", {"project": "demo"})
            out["stats"] = json.loads(stats.content[0].text)

            ctx = await session.call_tool(
                "memory_context", {"project": "demo", "agent_id": "a1", "task": "fix auth"}
            )
            out["context"] = json.loads(ctx.content[0].text)

            unknown = await session.call_tool("no_such_tool", {})
            out["unknown"] = (unknown.content[0].text, _is_error(unknown))

            missing = await session.call_tool("memory_search", {"query": "x"})
            out["missing"] = (missing.content[0].text, _is_error(missing))
            return out


def test_mcp_server_end_to_end(tmp_path):
    # Run from an unrelated directory, as Claude Code does.
    out = asyncio.run(asyncio.wait_for(_session_calls(str(tmp_path), cwd="/"), 60))

    assert out["tools"] == ["memory_search", "memory_store", "memory_stats", "memory_context"]
    assert out["store"] == ({"stored": True, "id": 1}, False)
    assert out["search"] == ["Auth uses JWT"]
    assert out["stats"]["total_observations"] == 1
    assert "budget_total" in out["context"]
    assert out["unknown"][1] and "Unknown tool" in out["unknown"][0]
    assert out["missing"][1] and "project" in out["missing"][0]
    assert (tmp_path / "memory.db").exists()
