"""Plugin hooks, run the way Claude Code runs them: a subprocess with JSON on stdin."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HOOKS = ROOT / "hooks"


def run_hook(name: str, payload, data_dir: Path, cwd: str = "/") -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT", "CLAUDE_PLUGIN_DATA")}
    env["AGENT_MEMORY_DATA"] = str(data_dir)
    stdin = payload if isinstance(payload, str) else json.dumps(payload)
    return subprocess.run(
        [sys.executable, str(HOOKS / name)],
        input=stdin, capture_output=True, text=True, cwd=cwd, env=env, timeout=60,
    )


def tool_event(tool_name, tool_input, tool_response, cwd="/work/my-app"):
    return {
        "session_id": "sess-123",
        "transcript_path": "/tmp/t.jsonl",
        "cwd": cwd,
        "hook_event_name": "PostToolUse",
        "tool_name": tool_name,
        "tool_input": tool_input,
        "tool_response": tool_response,
    }


def stored(data_dir: Path, project="my-app"):
    sys.path.insert(0, str(ROOT))
    from src.memory.store import MemoryStore

    store = MemoryStore(sqlite_path=str(data_dir / "memory.db"), chroma_path=None)
    try:
        return store.get_recent_observations(project=project, limit=50)
    finally:
        store.close()


def test_post_tool_use_reads_claude_code_payloads(tmp_path):
    events = [
        tool_event("Bash", {"command": "pytest -q"},
                   {"stdout": "12 passed in 0.4s", "stderr": "", "interrupted": False}),
        tool_event("Read", {"file_path": "/work/my-app/src/auth.py"},
                   {"type": "text", "file": {"filePath": "/work/my-app/src/auth.py",
                                             "content": "import jwt\n\ndef login():\n    pass\n"}}),
        tool_event("Edit", {"file_path": "/work/my-app/src/auth.py",
                            "old_string": "pass", "new_string": "return token"},
                   {"filePath": "/work/my-app/src/auth.py"}),
        tool_event("Grep", {"pattern": "jwt", "path": "src"}, "src/auth.py:1:import jwt"),
    ]
    for event in events:
        result = run_hook("post_tool_use.py", event, tmp_path)
        assert result.returncode == 0, result.stderr
        assert result.stdout == ""
        assert result.stderr == ""

    obs = {o.title: o for o in stored(tmp_path)}
    assert set(obs) == {"Ran: pytest -q", "Read auth.py", "Edited auth.py", "Searched for 'jwt'"}
    assert "12 passed" in obs["Ran: pytest -q"].narrative  # tool_response was captured
    assert "(4 lines)" in obs["Read auth.py"].narrative
    assert obs["Edited auth.py"].files_modified == ["/work/my-app/src/auth.py"]
    assert obs["Edited auth.py"].obs_type == "change"
    assert "Match: src/auth.py:1:import jwt" in obs["Searched for 'jwt'"].facts
    assert {o.session_id for o in obs.values()} == {"sess-123"}


def test_post_tool_use_skips_memory_tools_and_never_fails(tmp_path):
    mcp_call = tool_event("mcp__plugin_agent-memory_agent-memory__memory_search",
                          {"query": "x", "project": "my-app"}, "[]")
    assert run_hook("post_tool_use.py", mcp_call, tmp_path).returncode == 0
    assert stored(tmp_path) == []

    for bad in ["", "not json", "[1, 2]"]:
        result = run_hook("post_tool_use.py", bad, tmp_path)
        assert result.returncode == 0
        assert result.stdout == ""


def test_session_start_injects_memory_in_claude_code_format(tmp_path):
    start = {"session_id": "sess-2", "cwd": "/work/my-app", "hook_event_name": "SessionStart",
             "source": "startup"}

    # No memory yet: print nothing.
    empty = run_hook("session_start.py", start, tmp_path)
    assert (empty.returncode, empty.stdout) == (0, "")

    run_hook("post_tool_use.py", tool_event("Bash", {"command": "make deploy"},
                                            {"stdout": "deployed v2", "stderr": ""}), tmp_path)
    result = run_hook("session_start.py", start, tmp_path)
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    context = out["hookSpecificOutput"]["additionalContext"]
    assert "my-app" in context and "make deploy" in context
    assert "Observations: 1" in context

    # Another project sees nothing.
    other = run_hook("session_start.py", {**start, "cwd": "/work/other"}, tmp_path)
    assert other.stdout == ""


def test_hooks_and_mcp_server_share_memory(tmp_path):
    pytest.importorskip("mcp")
    import asyncio

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    run_hook("post_tool_use.py", tool_event("Bash", {"command": "alembic upgrade head"},
                                            {"stdout": "migrated users table", "stderr": ""}),
             tmp_path)

    async def search():
        params = StdioServerParameters(
            command=sys.executable, args=[str(ROOT / "plugin" / "mcp_server.py")], cwd="/",
            env={**os.environ, "AGENT_MEMORY_DATA": str(tmp_path)},
        )
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                res = await s.call_tool("memory_search", {"query": "alembic", "project": "my-app"})
                return json.loads(res.content[0].text)

    found = asyncio.run(asyncio.wait_for(search(), 60))
    assert [o["title"] for o in found] == ["Ran: alembic upgrade head"]


def test_hooks_json_points_at_existing_scripts():
    config = json.loads((HOOKS / "hooks.json").read_text())["hooks"]
    for event, script in [("PostToolUse", "post_tool_use.py"), ("SessionStart", "session_start.py")]:
        hook = config[event][0]["hooks"][0]
        assert script in hook["command"] and "${CLAUDE_PLUGIN_ROOT}" in hook["command"]
        assert (HOOKS / script).exists()
        assert hook["timeout"] <= 60  # seconds


def test_no_env_file_is_tracked():
    """.env holds API keys; it must stay untracked (only .env.example is committed)."""
    tracked = subprocess.run(["git", "ls-files", ".env", "*/.env"], cwd=ROOT,
                             capture_output=True, text=True).stdout.split()
    assert tracked == [], f"remove from git: git rm --cached {' '.join(tracked)}"
