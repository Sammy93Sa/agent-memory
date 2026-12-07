"""
OpenRouter client — one OpenAI-compatible endpoint for hundreds of models.

Docs: https://openrouter.ai/docs/quickstart
Models (pick by slug, e.g. "anthropic/claude-opus-5.5"): https://openrouter.ai/models

The API key is read from the OPENROUTER_API_KEY environment variable and is
never written to disk. Create one at https://openrouter.ai/keys.
"""

import os
from typing import Optional

import openai
from openai import OpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "anthropic/claude-opus-5.5"


class OpenRouterError(RuntimeError):
    """Raised when an OpenRouter request cannot be completed."""


def get_client(api_key: Optional[str] = None) -> OpenAI:
    """Return an OpenAI client pointed at OpenRouter."""
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise OpenRouterError(
            "OPENROUTER_API_KEY is not set. Create a key at "
            "https://openrouter.ai/keys and export it, e.g.\n"
            "  export OPENROUTER_API_KEY=sk-or-..."
        )
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=key,
        max_retries=2,  # SDK retries 429/5xx/connection errors with backoff
        timeout=60.0,
        default_headers={
            # Optional attribution headers (shown in openrouter.ai rankings).
            "HTTP-Referer": "https://github.com/sammy93sa/agent-memory",
            "X-OpenRouter-Title": "agent-memory",
        },
    )


def chat(
    prompt: str,
    model: str = DEFAULT_MODEL,
    system: Optional[str] = None,
    max_tokens: int = 512,
    client: Optional[OpenAI] = None,
) -> str:
    """Send one chat request and return the reply text.

    Raises OpenRouterError with a readable message on any failure.
    """
    client = client or get_client()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    try:
        resp = client.chat.completions.create(
            model=model, messages=messages, max_tokens=max_tokens
        )
    except openai.AuthenticationError as e:
        raise OpenRouterError(f"Invalid or missing API key (401): {e.message}") from e
    except openai.PermissionDeniedError as e:
        raise OpenRouterError(f"Request refused (403, e.g. moderation): {e.message}") from e
    except openai.NotFoundError as e:
        raise OpenRouterError(
            f"Unknown model '{model}' (404). See https://openrouter.ai/models"
        ) from e
    except openai.RateLimitError as e:
        raise OpenRouterError(f"Rate limited (429) after retries: {e.message}") from e
    except openai.APIStatusError as e:
        # 402 = out of credits, 400 = bad request, 5xx = provider/upstream error
        raise OpenRouterError(f"OpenRouter returned {e.status_code}: {e.message}") from e
    except openai.APITimeoutError as e:
        raise OpenRouterError("Request to OpenRouter timed out") from e
    except openai.APIConnectionError as e:
        raise OpenRouterError(f"Could not reach OpenRouter: {e}") from e

    # OpenRouter can return HTTP 200 with an error object (e.g. a provider
    # failed mid-request), so check the body too.
    err = getattr(resp, "error", None)
    if err:
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise OpenRouterError(f"Provider error: {msg}")
    if not resp.choices:
        raise OpenRouterError("OpenRouter returned no choices")

    content = resp.choices[0].message.content
    if not content:
        reason = resp.choices[0].finish_reason
        raise OpenRouterError(f"Empty reply (finish_reason={reason})")
    return content
