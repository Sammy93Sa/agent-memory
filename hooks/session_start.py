#!/usr/bin/env python3
"""
SessionStart hook: inject the project's recent memory into the new session.

Claude Code sends JSON on stdin with session_id, cwd and source. When the
project has stored observations, the hook prints

  {"hookSpecificOutput": {"hookEventName": "SessionStart",
                          "additionalContext": "<memory>"}}

which Claude Code adds to the session's context. With no memory it prints
nothing. It always exits 0, so a memory problem never blocks the session.
"""

import json
import os
import sys
from pathlib import Path

# This file lives in <plugin root>/hooks/; src/ is in the plugin root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.memory.context_builder import ContextBuilder  # noqa: E402
from src.memory.store import MemoryStore  # noqa: E402


def data_dir() -> Path:
    """Same directory the MCP server uses (see .mcp.json)."""
    return Path(
        os.environ.get("AGENT_MEMORY_DATA")
        or os.environ.get("CLAUDE_PLUGIN_DATA")
        or REPO_ROOT / "data"
    )


def project_name(payload: dict) -> str:
    return os.environ.get("CLAUDE_PROJECT") or Path(payload.get("cwd") or Path.cwd()).name


def build_context(payload: dict) -> str:
    """Return the memory context for this project, or "" if there is none."""
    db_path = data_dir() / "memory.db"
    if not db_path.exists():
        return ""

    project = project_name(payload)
    store = MemoryStore(sqlite_path=str(db_path), chroma_path=None)
    try:
        if not store.get_recent_observations(project=project, limit=1):
            return ""

        # Size the context for the model in use (ANTHROPIC_MODEL, CLAUDE_MODEL, ...).
        from src.profiles import detect_profile

        builder = ContextBuilder.from_profile(store, detect_profile())
        context = builder.build(
            project=project,
            agent_id=os.environ.get("CLAUDE_AGENT_ID", "claude-code"),
            task_description="Starting new session. Here is relevant context from previous work.",
        )

        economics = store.get_token_economics(project)
        ratio = (
            round(economics["discovery_tokens"] / economics["read_tokens"], 1)
            if economics["read_tokens"] > 0
            else 0
        )
        return (
            f"# agent-memory: what happened before in project '{project}'\n"
            f"Use the memory_search tool (project=\"{project}\") to look up more.\n\n"
            f"{context}\n\n"
            f"## Memory Status\n"
            f"Observations: {economics['total_observations']} | "
            f"Compression: {ratio}:1 | "
            f"Token savings: {economics['savings_percent']}%"
        )
    finally:
        store.close()


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        context = build_context(payload)
        if context:
            print(json.dumps({
                "hookSpecificOutput": {
                    "hookEventName": "SessionStart",
                    "additionalContext": context,
                }
            }))
    except Exception as e:  # never break the user's session over memory
        print(f"agent-memory SessionStart hook: {type(e).__name__}: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
