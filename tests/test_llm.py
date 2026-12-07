"""Tests for src/llm.py: provider choice, model mapping, and the OpenRouter adapter."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("openai")
from openai import OpenAI

import src.llm as llm
from src.agents.openrouter import OpenRouterError
from src.cache.prompt_cache import build_cached_messages, extract_cache_metrics


class _Fake(BaseHTTPRequestHandler):
    reply = (200, {})
    last_request = None

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("content-length", 0)))
        _Fake.last_request = json.loads(body)
        status, payload = self.reply
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


@pytest.fixture
def adapter(server):
    def make(payload, status=200):
        _Fake.reply = (status, payload)
        _Fake.last_request = None
        client = OpenAI(
            base_url=f"http://127.0.0.1:{server.server_port}/api/v1", api_key="t", max_retries=0
        )
        return llm.OpenRouterMessagesClient(client=client)

    return make


def completion(content="Done.", finish_reason="stop", tool_calls=None, usage=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "gen-1", "object": "chat.completion", "created": 0,
        "model": "anthropic/claude-haiku-4.5",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": usage or {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }


@pytest.mark.parametrize("model,slug", [
    ("claude-haiku-4-5-20251001", "anthropic/claude-haiku-4.5"),
    ("claude-sonnet-4-6-20250514", "anthropic/claude-sonnet-4.6"),
    ("claude-opus-5-5", "anthropic/claude-opus-5.5"),
    ("claude-sonnet-5", "anthropic/claude-sonnet-5"),
    ("openai/gpt-5.6-luna", "openai/gpt-5.6-luna"),
])
def test_model_mapping(model, slug):
    assert llm.to_openrouter_model(model) == slug


@pytest.fixture
def clean_env(monkeypatch):
    for k in ["LLM_PROVIDER", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm, "load_dotenv", lambda: [])  # ignore any real .env
    return monkeypatch


def test_provider_detection(clean_env):
    assert llm.detect_provider() == "anthropic"  # no keys: original behaviour
    clean_env.setenv("OPENROUTER_API_KEY", "x")
    assert llm.detect_provider() == "openrouter"
    clean_env.setenv("ANTHROPIC_API_KEY", "y")
    assert llm.detect_provider() == "anthropic"  # Anthropic key wins
    clean_env.setenv("LLM_PROVIDER", "OpenRouter")
    assert llm.detect_provider() == "openrouter"  # explicit choice wins
    clean_env.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(llm.LLMConfigError):
        llm.detect_provider()


def test_cached_payload_translated_and_usage_mapped(adapter):
    payload = build_cached_messages(
        system_prompt="You are a researcher.",
        shared_context="Project facts.",
        episodic_context="Past work.",
        user_message="Find X.",
    )
    usage = {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1050,
             "prompt_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 100}}
    client = adapter(completion("Findings here.", usage=usage))
    resp = client.messages.create(model="claude-haiku-4-5-20251001", max_tokens=300, **payload)

    req = _Fake.last_request
    assert req["model"] == "anthropic/claude-haiku-4.5"
    assert req["max_tokens"] == 300
    system = req["messages"][0]
    assert system["role"] == "system"
    assert system["content"][0]["cache_control"] == {"type": "ephemeral"}
    roles = [m["role"] for m in req["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert req["messages"][1]["content"][0]["cache_control"] == {"type": "ephemeral"}

    assert [b.text for b in resp.content] == ["Findings here."]
    assert resp.stop_reason == "end_turn"
    metrics = extract_cache_metrics(resp)
    assert metrics["input_tokens"] == 300  # 1000 - 600 read - 100 write
    assert metrics["output_tokens"] == 50
    assert metrics["cache_read_tokens"] == 600
    assert metrics["cache_creation_tokens"] == 100


def test_tools_round_trip(adapter):
    tool_calls = [{"id": "call_1", "type": "function",
                   "function": {"name": "lookup", "arguments": '{"q": "jwt"}'}}]
    client = adapter(completion(None, finish_reason="tool_calls", tool_calls=tool_calls))
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[
            {"role": "user", "content": "Look it up"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "call_0", "name": "lookup", "input": {"q": "a"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_0", "content": "result a"}]},
        ],
        tools=[{"name": "lookup", "description": "Find", "input_schema": {
            "type": "object", "properties": {"q": {"type": "string"}}}}],
    )
    req = _Fake.last_request
    assert req["tools"][0]["function"]["name"] == "lookup"
    assert req["tools"][0]["function"]["parameters"]["properties"]["q"]["type"] == "string"
    assert req["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"q": "a"}'
    assert req["messages"][2] == {"role": "tool", "tool_call_id": "call_0", "content": "result a"}

    assert resp.stop_reason == "tool_use"
    assert resp.content[0].type == "tool_use"
    assert resp.content[0].name == "lookup" and resp.content[0].input == {"q": "jwt"}


def test_errors_raise_openrouter_error(adapter):
    client = adapter({"error": {"code": 402, "message": "Insufficient credits"}}, status=402)
    with pytest.raises(OpenRouterError, match="402"):
        client.messages.create(model="claude-haiku-4-5", max_tokens=10,
                               messages=[{"role": "user", "content": "hi"}])


def test_make_client_uses_openrouter_for_agents(clean_env):
    clean_env.setenv("OPENROUTER_API_KEY", "sk-or-test")
    from src.agents.base import Agent, AgentConfig
    from src.memory.store import MemoryStore
    import tempfile, os

    with tempfile.TemporaryDirectory() as d:
        store = MemoryStore(sqlite_path=os.path.join(d, "m.db"), chroma_path=None)
        agent = Agent(AgentConfig(agent_type="researcher", system_prompt="x"), store, "p")
        assert isinstance(agent.client, llm.OpenRouterMessagesClient)
        assert isinstance(agent.condenser.client, llm.OpenRouterMessagesClient)
