"""
OpenRouter demo: send one prompt to any model on OpenRouter.

Usage:
  export OPENROUTER_API_KEY=sk-or-...           # https://openrouter.ai/keys
  python run_openrouter.py
  python run_openrouter.py "Explain RAG in one sentence"
  python run_openrouter.py --model openai/gpt-5.6-luna "Hello"
"""

import argparse
import re
import sys

from src.agents.openrouter import DEFAULT_MODEL, OpenRouterError, chat


# Control characters other than tab and newline (e.g. ANSI escapes) are shown
# escaped so remote text cannot rewrite the terminal.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def safe(text: str) -> str:
    return _CONTROL.sub(lambda m: f"\\x{ord(m.group()):02x}", text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("prompt", nargs="?", default="Say hello in five words.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter model slug")
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    try:
        reply = chat(args.prompt, model=args.model, max_tokens=args.max_tokens)
    except OpenRouterError as e:
        print(f"Error: {safe(str(e))}", file=sys.stderr)
        return 1

    print(f"[{safe(args.model)}]\n{safe(reply)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
