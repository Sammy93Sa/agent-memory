"""
OpenRouter client — one OpenAI-compatible endpoint for hundreds of models.

Docs: https://openrouter.ai/docs/quickstart
Models (pick by slug, e.g. "anthropic/claude-opus-5.5"): https://openrouter.ai/models

The API key is read from the OPENROUTER_API_KEY environment variable, or from
a gitignored .env file. Never put it in code. Create one at https://openrouter.ai/keys.
"""

import os
from typing import Optional

import openai
from openai import OpenAI

from ..env import load_dotenv

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "anthropic/claude-opus-5.5"


class OpenRouterError(RuntimeError):
    """Raised when an OpenRouter request cannot be completed."""


def get_client(api_key: Optional[str] = None) -> OpenAI:
    """Return an OpenAI client pointed at OpenRouter.

    The key comes from api_key, else OPENROUTER_API_KEY in the environment,
    else a .env file in the current directory or the repository root.
    """
    if not api_key:
        load_dotenv()
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise OpenRouterError(
            "OPENROUTER_API_KEY is not set. Create a key at "
            "https://openrouter.ai/keys and either export it:\n"
            "  export OPENROUTER_API_KEY=sk-or-...\n"
            "or put this line in a .env file at the repository root:\n"
            "  OPENROUTER_API_KEY=sk-or-..."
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
    owns_client = client is None
    client = client or get_client()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    try:
        resp = create_completion(client, model=model, messages=messages, max_tokens=max_tokens)
        return _reply_text(resp)
    finally:
        if owns_client:
            client.close()


def create_completion(client: OpenAI, **kwargs):
    """Call chat.completions.create, mapping every failure to OpenRouterError.

    Also checks the 200 body for a provider error, so a returned response is
    a real completion with at least one choice.
    """
    model = kwargs.get("model")
    try:
        resp = client.chat.completions.create(**kwargs)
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
    except (openai.APIError, ValueError) as e:
        # Malformed or non-JSON body, or a response the SDK could not validate.
        raise OpenRouterError(f"Unreadable response from OpenRouter: {e}") from e
    _check_response(resp)
    return resp


def _error_message(err) -> str:
    if isinstance(err, dict):
        return str(err.get("message") or err)
    return str(getattr(err, "message", None) or err)


def _check_response(resp) -> None:
    """Raise OpenRouterError unless resp is a completion without errors."""
    # OpenRouter can return HTTP 200 with an error object, either at the top
    # level or on a choice that also carries partial text. Check both.
    err = getattr(resp, "error", None)
    if err:
        raise OpenRouterError(f"Provider error: {_error_message(err)}")

    choices = getattr(resp, "choices", None)
    if not isinstance(choices, list):
        raise OpenRouterError(f"Unexpected response from OpenRouter: {str(resp)[:200]!r}")
    if not choices:
        raise OpenRouterError("OpenRouter returned no choices")

    choice = choices[0]
    choice_err = getattr(choice, "error", None)
    if choice_err:
        raise OpenRouterError(f"Provider error: {_error_message(choice_err)}")
    if getattr(choice, "finish_reason", None) == "error":
        raise OpenRouterError("Provider error (finish_reason=error)")


def _reply_text(resp) -> str:
    """Return the first choice's text from a checked response."""
    choice = resp.choices[0]
    content = getattr(getattr(choice, "message", None), "content", None)
    if not isinstance(content, str) or not content:
        raise OpenRouterError(f"Empty reply (finish_reason={choice.finish_reason})")
    return content
