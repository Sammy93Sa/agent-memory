"""
Memory tools exposed by the MCP server, independent of the MCP SDK version.

TOOLS holds each tool's name, description and JSON input schema.
call_tool() runs one tool against a MemoryStore and returns JSON text.
Keeping this free of MCP imports lets it be tested directly and served by
either major version of the `mcp` package (see mcp_server.py).
"""

import json
import os

from src.memory.context_builder import ContextBuilder
from src.memory.store import MemoryStore, Observation

TOOLS = [
    {
        "name": "memory_search",
        "description": "Semantic/FTS search across observations in the memory store.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text"},
                "project": {"type": "string", "description": "Project identifier"},
                "limit": {"type": "integer", "description": "Max results to return", "default": 5},
            },
            "required": ["query", "project"],
        },
    },
    {
        "name": "memory_store",
        "description": "Store a compressed observation into the memory system.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Observation title"},
                "narrative": {"type": "string", "description": "Brief narrative of what happened"},
                "facts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of factual findings",
                },
                "obs_type": {
                    "type": "string",
                    "description": "Type: discovery, bugfix, feature, refactor, change, decision",
                    "default": "discovery",
                },
                "project": {"type": "string", "description": "Project identifier"},
            },
            "required": ["title", "narrative", "facts", "project"],
        },
    },
    {
        "name": "memory_stats",
        "description": "Return token economics dashboard: compression ratio, savings %, estimated dollars saved, observation count.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Project identifier"},
            },
            "required": ["project"],
        },
    },
    {
        "name": "memory_context",
        "description": "Build and return injected context within token budget for an agent.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Project identifier"},
                "agent_id": {"type": "string", "description": "Agent identifier"},
                "task": {"type": "string", "description": "Current task description"},
            },
            "required": ["project", "agent_id", "task"],
        },
    },
]

# Input price used to turn saved tokens into dollars. Default: Sonnet 4.6, the
# SDK's default model, at $3 per million input tokens. Override with
# AGENT_MEMORY_PRICE_PER_MTOK to match the model you use.
DEFAULT_PRICE_PER_MTOK = 3.0


def price_per_mtok() -> float:
    raw = os.environ.get("AGENT_MEMORY_PRICE_PER_MTOK", "").strip()
    try:
        value = float(raw) if raw else DEFAULT_PRICE_PER_MTOK
    except ValueError:
        return DEFAULT_PRICE_PER_MTOK
    return value if value >= 0 else DEFAULT_PRICE_PER_MTOK


_REQUIRED = {t["name"]: t["inputSchema"]["required"] for t in TOOLS}


class ToolError(ValueError):
    """An unknown tool or invalid arguments; reported to the client as an error."""


def call_tool(store: MemoryStore, name: str, arguments: dict | None) -> str:
    """Run one memory tool and return its result as JSON text."""
    if name not in _REQUIRED:
        raise ToolError(f"Unknown tool: {name}")
    arguments = arguments or {}
    missing = [k for k in _REQUIRED[name] if k not in arguments]
    if missing:
        raise ToolError(f"{name}: missing required argument(s): {', '.join(missing)}")

    if name == "memory_search":
        results = store.semantic_search(
            query=arguments["query"],
            project=arguments["project"],
            limit=int(arguments.get("limit", 5)),
        )
        output = [
            {
                "id": obs.id,
                "type": obs.obs_type,
                "title": obs.title,
                "narrative": obs.narrative,
                "facts": obs.facts,
                "agent_id": obs.agent_id,
            }
            for obs in results
        ]
        return json.dumps(output, indent=2)

    if name == "memory_store":
        obs = Observation(
            agent_id=arguments.get("agent_id", "claude-code"),
            project=arguments["project"],
            session_id=arguments.get("session_id", "mcp-session"),
            obs_type=arguments.get("obs_type", "discovery"),
            title=arguments["title"],
            narrative=arguments["narrative"],
            facts=arguments.get("facts", []),
        )
        obs_id = store.store_observation(obs)
        return json.dumps({"stored": True, "id": obs_id})

    if name == "memory_stats":
        economics = store.get_token_economics(arguments["project"])
        compression_ratio = (
            round(economics["discovery_tokens"] / economics["read_tokens"], 1)
            if economics["read_tokens"] > 0
            else 0
        )
        result = {
            "total_observations": economics["total_observations"],
            "discovery_tokens": economics["discovery_tokens"],
            "read_tokens": economics["read_tokens"],
            "compression_ratio": f"{compression_ratio}:1",
            "savings_tokens": economics["savings"],
            "savings_percent": f"{economics['savings_percent']}%",
        }
        price = price_per_mtok()
        result["estimated_savings_usd"] = round(max(economics["savings"], 0) * price / 1_000_000, 4)
        result["price_per_million_input_tokens_usd"] = price
        result["pricing_note"] = (
            "Estimate: saved tokens x input price. Set AGENT_MEMORY_PRICE_PER_MTOK "
            "to your model's price per million input tokens."
        )
        return json.dumps(result, indent=2)

    # memory_context
    builder = ContextBuilder(memory=store)
    context = builder.build(
        project=arguments["project"],
        agent_id=arguments["agent_id"],
        task_description=arguments["task"],
    )
    report = builder.get_token_report(context)
    result = {
        "context": context,
        "tokens_used": report["context_tokens"],
        "budget_total": report["budget_total"],
        "utilization_pct": report["utilization_pct"],
    }
    return json.dumps(result, indent=2)
