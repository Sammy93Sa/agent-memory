"""Direct tests of plugin/memory_tools.py (no MCP transport)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "plugin"))
from memory_tools import DEFAULT_PRICE_PER_MTOK, ToolError, call_tool  # noqa: E402

from src.memory.store import MemoryStore, Observation


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(sqlite_path=str(tmp_path / "m.db"), chroma_path=None)
    # One observation that compressed 1,000,000 raw tokens into a few.
    s.store_observation(Observation(
        agent_id="a", project="p", session_id="s", title="Big read",
        narrative="short", discovery_tokens=1_000_000,
    ))
    yield s
    s.close()


def test_stats_reports_dollars_at_default_price(store, monkeypatch):
    monkeypatch.delenv("AGENT_MEMORY_PRICE_PER_MTOK", raising=False)
    stats = json.loads(call_tool(store, "memory_stats", {"project": "p"}))
    saved = stats["savings_tokens"]
    assert 999_990 < saved < 1_000_000
    assert stats["price_per_million_input_tokens_usd"] == DEFAULT_PRICE_PER_MTOK == 3.0
    assert stats["estimated_savings_usd"] == round(saved * 3.0 / 1e6, 4)
    assert "AGENT_MEMORY_PRICE_PER_MTOK" in stats["pricing_note"]


@pytest.mark.parametrize("raw,price", [("4", 4.0), ("0.1", 0.1), ("oops", 3.0), ("-2", 3.0)])
def test_stats_price_override(store, monkeypatch, raw, price):
    monkeypatch.setenv("AGENT_MEMORY_PRICE_PER_MTOK", raw)
    stats = json.loads(call_tool(store, "memory_stats", {"project": "p"}))
    assert stats["price_per_million_input_tokens_usd"] == price
    assert stats["estimated_savings_usd"] == round(stats["savings_tokens"] * price / 1e6, 4)


def test_stats_empty_project_is_zero(store):
    stats = json.loads(call_tool(store, "memory_stats", {"project": "none"}))
    assert stats["total_observations"] == 0
    assert stats["estimated_savings_usd"] == 0


def test_errors(store):
    with pytest.raises(ToolError, match="Unknown tool"):
        call_tool(store, "nope", {})
    with pytest.raises(ToolError, match="project"):
        call_tool(store, "memory_stats", {})
