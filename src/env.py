"""
Minimal .env loader, so API keys can live in a local, gitignored file.

Reads KEY=VALUE lines. Blank lines and lines starting with # are ignored,
an optional leading "export " is allowed, and matching single or double
quotes around the value are removed. Variables already set in the
environment are never overwritten.
"""

import os
from pathlib import Path
from typing import Iterable, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(paths: Optional[Iterable[Path]] = None) -> list[str]:
    """Load .env files into os.environ and return the names that were set.

    By default reads ./.env (current directory), then the repository's .env.
    """
    if paths is None:
        paths = [Path.cwd() / ".env", REPO_ROOT / ".env"]

    loaded: list[str] = []
    seen: set[Path] = set()
    for path in paths:
        path = Path(path).resolve()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value
                loaded.append(key)
    return loaded
