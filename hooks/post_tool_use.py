#!/usr/bin/env python3
"""
PostToolUse hook: compress a tool call into a memory observation.

Claude Code sends JSON on stdin with session_id, cwd, tool_name, tool_input
and tool_response (a string or an object, depending on the tool). The hook
stores one compact observation and writes nothing to stdout. It always exits
0, so a memory problem never blocks or disturbs the session; errors go to
stderr, which Claude Code shows only in verbose mode.
"""

import json
import os
import sys
from pathlib import Path

# This file lives in <plugin root>/hooks/; src/ is in the plugin root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.memory.store import MemoryStore, Observation  # noqa: E402

MEMORY_TOOLS = {"memory_search", "memory_store", "memory_stats", "memory_context"}
CHARS_PER_TOKEN = 4


def data_dir() -> Path:
    """Same directory the MCP server uses (see .mcp.json)."""
    return Path(
        os.environ.get("AGENT_MEMORY_DATA")
        or os.environ.get("CLAUDE_PLUGIN_DATA")
        or REPO_ROOT / "data"
    )


def project_name(payload: dict) -> str:
    return os.environ.get("CLAUDE_PROJECT") or Path(payload.get("cwd") or Path.cwd()).name


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def response_text(response) -> str:
    """Flatten a tool_response (string, dict or list) into text."""
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        # Common shapes: Bash {stdout, stderr}, Read {file: {content}}, MCP/content lists.
        parts = []
        for key in ("stdout", "stderr", "content", "output", "result", "text"):
            value = response.get(key)
            if isinstance(value, str):
                parts.append(value)
            elif isinstance(value, list):
                parts.append(response_text(value))
        file_info = response.get("file")
        if isinstance(file_info, dict) and isinstance(file_info.get("content"), str):
            parts.append(file_info["content"])
        filenames = response.get("filenames")
        if isinstance(filenames, list):
            parts.append("\n".join(map(str, filenames)))
        return "\n".join(p for p in parts if p) or json.dumps(response)
    if isinstance(response, list):
        return "\n".join(
            item.get("text", "") if isinstance(item, dict) else str(item) for item in response
        )
    return str(response)


def classify_tool_type(tool_name: str) -> str:
    if tool_name in {"Edit", "Write", "NotebookEdit"}:
        return "change"
    return "discovery"


def compress_tool_output(tool_name: str, tool_input: dict, tool_output: str) -> dict:
    title = f"{tool_name} call"
    narrative = ""
    facts: list[str] = []
    files_read: list[str] = []
    files_modified: list[str] = []
    lines = [line for line in tool_output.splitlines() if line.strip()] if tool_output else []

    if tool_name == "Read":
        file_path = tool_input.get("file_path", "unknown")
        files_read.append(file_path)
        title = f"Read {Path(file_path).name}"
        narrative = f"Read {file_path} ({len(tool_output.splitlines())} lines)"

    elif tool_name in ("Edit", "Write", "NotebookEdit"):
        file_path = tool_input.get("file_path") or tool_input.get("notebook_path", "unknown")
        files_modified.append(file_path)
        verb = {"Edit": "Edited", "Write": "Wrote", "NotebookEdit": "Edited notebook"}[tool_name]
        title = f"{verb} {Path(file_path).name}"
        if tool_name == "Edit":
            old = tool_input.get("old_string", "")
            new = tool_input.get("new_string", "")
            narrative = f"Modified {file_path}: replaced {len(old)} chars with {len(new)} chars"
        elif tool_name == "Write":
            narrative = f"Wrote {file_path} ({len(tool_input.get('content', ''))} chars)"
        else:
            narrative = f"Edited notebook {file_path}"

    elif tool_name == "Grep":
        pattern = tool_input.get("pattern", "")
        path = tool_input.get("path", ".")
        title = f"Searched for '{pattern[:50]}'"
        narrative = f"Grep for '{pattern}' in {path}: {len(lines)} result lines"
        facts.append(f"Pattern: {pattern}")
        facts.extend(f"Match: {line[:120]}" for line in lines[:5])

    elif tool_name == "Glob":
        pattern = tool_input.get("pattern", "")
        title = f"Glob '{pattern}'"
        narrative = f"Found {len(lines)} files matching '{pattern}'"
        facts.extend(f"File: {line[:120]}" for line in lines[:5])

    elif tool_name == "Bash":
        command = tool_input.get("command", "")
        title = f"Ran: {command[:60]}"
        preview = (tool_output[:200] + "...") if len(tool_output) > 200 else tool_output
        narrative = f"Command: {command}\nOutput: {preview}"

    else:
        input_summary = json.dumps(tool_input)[:150]
        preview = (tool_output[:200] + "...") if len(tool_output) > 200 else tool_output
        narrative = f"Input: {input_summary}\nOutput: {preview}"

    return {
        "title": title,
        "narrative": narrative,
        "facts": facts,
        "obs_type": classify_tool_type(tool_name),
        "files_read": files_read,
        "files_modified": files_modified,
        "discovery_tokens": estimate_tokens(json.dumps(tool_input) + tool_output),
    }


def is_memory_tool(tool_name: str) -> bool:
    # MCP tools arrive prefixed, e.g. mcp__plugin_agent-memory_agent-memory__memory_search.
    return tool_name.rsplit("__", 1)[-1] in MEMORY_TOOLS


def handle(payload: dict) -> bool:
    """Store an observation for one tool call. Returns True if one was stored."""
    tool_name = payload.get("tool_name", "")
    if not tool_name or is_memory_tool(tool_name):
        return False

    tool_input = payload.get("tool_input") or {}
    # tool_response is current; tool_output kept for older payloads.
    tool_output = response_text(payload.get("tool_response", payload.get("tool_output")))
    compressed = compress_tool_output(tool_name, tool_input, tool_output)

    directory = data_dir()
    directory.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(sqlite_path=str(directory / "memory.db"), chroma_path=None)
    try:
        store.store_observation(Observation(
            agent_id=os.environ.get("CLAUDE_AGENT_ID", "claude-code"),
            project=project_name(payload),
            session_id=payload.get("session_id") or "hook-session",
            obs_type=compressed["obs_type"],
            title=compressed["title"],
            narrative=compressed["narrative"],
            facts=compressed["facts"],
            files_read=compressed["files_read"],
            files_modified=compressed["files_modified"],
            discovery_tokens=compressed["discovery_tokens"],
        ))
    finally:
        store.close()
    return True


def main() -> int:
    try:
        raw = sys.stdin.read()
        if raw.strip():
            handle(json.loads(raw))
    except Exception as e:  # never break the user's session over memory
        print(f"agent-memory PostToolUse hook: {type(e).__name__}: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
