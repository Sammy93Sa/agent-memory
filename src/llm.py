"""
LLM client factory: the Anthropic SDK, or OpenRouter behind the same interface.

The agents, router and condenser call `client.messages.create(...)` in the
Anthropic Messages format. make_client() returns:

- anthropic.Anthropic()        when ANTHROPIC_API_KEY is set (the default), or
- OpenRouterMessagesClient()   when only OPENROUTER_API_KEY is set.

Set LLM_PROVIDER=anthropic or LLM_PROVIDER=openrouter to choose explicitly.
Keys may also come from a gitignored .env file (see src/env.py).

OpenRouterMessagesClient translates the request to OpenRouter's
OpenAI-compatible chat API and the reply back into Anthropic's shape:
`response.content[i].text`, `response.usage.input_tokens`, and so on.
Anthropic model IDs are mapped to OpenRouter slugs, e.g.
"claude-haiku-4-5-20251001" -> "anthropic/claude-haiku-4.5"; a slug that
already contains "/" (any OpenRouter model) is passed through unchanged.
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from .env import load_dotenv

PROVIDERS = ("anthropic", "openrouter")


class LLMConfigError(RuntimeError):
    """No usable provider is configured."""


def detect_provider() -> str:
    """Return "anthropic" or "openrouter" from LLM_PROVIDER or the keys present."""
    load_dotenv()
    explicit = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if explicit:
        if explicit not in PROVIDERS:
            raise LLMConfigError(
                f"LLM_PROVIDER must be one of {', '.join(PROVIDERS)}, got {explicit!r}"
            )
        return explicit
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENROUTER_API_KEY"):
        return "openrouter"
    # Neither key: keep the original behaviour (the Anthropic SDK reports the
    # missing key when a call is made).
    return "anthropic"


def make_client(provider: Optional[str] = None):
    """Create a client with an Anthropic-style `messages.create` method."""
    provider = provider or detect_provider()
    if provider == "openrouter":
        return OpenRouterMessagesClient()
    import anthropic

    return anthropic.Anthropic()


_DATE_SUFFIX = re.compile(r"-\d{8}$")
_VERSION = re.compile(r"^(claude-[a-z]+)-(\d+)(?:-(\d+))?$")


def to_openrouter_model(model: str) -> str:
    """Map an Anthropic model ID to an OpenRouter slug."""
    if "/" in model:
        return model
    base = _DATE_SUFFIX.sub("", model)
    m = _VERSION.match(base)
    if m:
        family, major, minor = m.groups()
        version = f"{major}.{minor}" if minor else major
        return f"anthropic/{family}-{version}"
    return f"anthropic/{base}"


# ---- Anthropic-shaped response objects -------------------------------------


@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict
    type: str = "tool_use"


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


@dataclass
class Message:
    id: str
    model: str
    content: list = field(default_factory=list)
    stop_reason: Optional[str] = None
    usage: Usage = field(default_factory=Usage)
    role: str = "assistant"
    type: str = "message"


_STOP_REASONS = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "content_filter": "refusal",
}


# ---- Request translation ----------------------------------------------------


def _text_part(block: dict) -> dict:
    part = {"type": "text", "text": block["text"]}
    # OpenRouter passes cache_control through to Anthropic models, so the
    # prompt-cache breakpoints keep working.
    if "cache_control" in block:
        part["cache_control"] = block["cache_control"]
    return part


def _convert_content(content: Any) -> Any:
    """Convert Anthropic message content to OpenAI-style content."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        btype = block.get("type")
        if btype == "text":
            parts.append(_text_part(block))
        elif btype == "image" and block.get("source", {}).get("type") == "base64":
            src = block["source"]
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{src['media_type']};base64,{src['data']}"},
            })
        else:
            raise ValueError(f"OpenRouter adapter does not support content block type {btype!r}")
    return parts


def _convert_messages(messages: list[dict]) -> list[dict]:
    out = []
    for msg in messages:
        content = msg["content"]
        blocks = content if isinstance(content, list) else []
        tool_results = [b for b in blocks if b.get("type") == "tool_result"]
        tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
        rest = [b for b in blocks if b.get("type") not in ("tool_result", "tool_use")]

        for b in tool_results:
            result = b.get("content", "")
            if isinstance(result, list):
                result = "".join(p.get("text", "") for p in result)
            out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": str(result)})

        if tool_uses:
            text = "".join(b.get("text", "") for b in rest if b.get("type") == "text")
            out.append({
                "role": "assistant",
                "content": text or None,
                "tool_calls": [
                    {
                        "id": b["id"],
                        "type": "function",
                        "function": {"name": b["name"], "arguments": json.dumps(b.get("input", {}))},
                    }
                    for b in tool_uses
                ],
            })
        elif isinstance(content, str) or rest:
            out.append({
                "role": msg["role"],
                "content": content if isinstance(content, str) else _convert_content(rest),
            })
    return out


def _convert_tools(tools: list[dict]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
            },
        }
        for t in tools
    ]


def _usage(resp) -> Usage:
    u = getattr(resp, "usage", None)
    if u is None:
        return Usage()
    prompt = getattr(u, "prompt_tokens", 0) or 0
    details = getattr(u, "prompt_tokens_details", None)
    cache_read = getattr(details, "cached_tokens", 0) or 0
    cache_write = getattr(details, "cache_write_tokens", 0) or 0
    return Usage(
        # Anthropic's input_tokens excludes cached tokens; OpenAI's prompt_tokens includes them.
        input_tokens=max(prompt - cache_read - cache_write, 0),
        output_tokens=getattr(u, "completion_tokens", 0) or 0,
        cache_creation_input_tokens=cache_write,
        cache_read_input_tokens=cache_read,
    )


class _Messages:
    def __init__(self, owner: "OpenRouterMessagesClient"):
        self._owner = owner

    def create(
        self,
        *,
        model: str,
        max_tokens: int,
        messages: list[dict],
        system: Any = None,
        tools: Optional[list[dict]] = None,
        temperature: Optional[float] = None,
        stop_sequences: Optional[list[str]] = None,
        **_ignored,
    ) -> Message:
        from .agents.openrouter import create_completion

        oa_messages = []
        if system:
            oa_messages.append({"role": "system", "content": _convert_content(system)})
        oa_messages.extend(_convert_messages(messages))

        kwargs: dict[str, Any] = {
            "model": to_openrouter_model(model),
            "max_tokens": max_tokens,
            "messages": oa_messages,
        }
        if tools:
            kwargs["tools"] = _convert_tools(tools)
        if temperature is not None:
            kwargs["temperature"] = temperature
        if stop_sequences:
            kwargs["stop"] = stop_sequences

        resp = create_completion(self._owner.client, **kwargs)
        choice = resp.choices[0]
        content: list = []
        text = getattr(choice.message, "content", None)
        if text:
            content.append(TextBlock(text=text))
        for call in getattr(choice.message, "tool_calls", None) or []:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": call.function.arguments}
            content.append(ToolUseBlock(id=call.id, name=call.function.name, input=args))

        return Message(
            id=getattr(resp, "id", ""),
            model=getattr(resp, "model", kwargs["model"]),
            content=content,
            stop_reason=_STOP_REASONS.get(choice.finish_reason, choice.finish_reason),
            usage=_usage(resp),
        )


class OpenRouterMessagesClient:
    """Anthropic-style client (`.messages.create`) backed by OpenRouter."""

    def __init__(self, client=None):
        if client is None:
            from .agents.openrouter import get_client

            client = get_client()
        self.client = client
        self.messages = _Messages(self)

    def close(self) -> None:
        self.client.close()
