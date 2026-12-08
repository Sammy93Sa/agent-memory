#!/usr/bin/env python3
"""Print the GitHub release notes for one version, taken from CHANGELOG.md.

Usage: python scripts/release_notes.py 0.1.0

Exits with an error if the version is malformed, has no CHANGELOG section,
or does not match the version in plugin.json, marketplace.json, pyproject.toml and setup.py.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?$")

INTRO = """This fork of [Keshab0310/agent-memory](https://github.com/Keshab0310/agent-memory) is maintained separately.

Install the Claude Code plugin:

```bash
claude plugin marketplace add Sammy93Sa/agent-memory
claude plugin install agent-memory@keshab-plugins
```

The plugin needs Python 3.10+ on your PATH as `python`, and `pip install mcp`.
"""


class ReleaseError(Exception):
    pass


def changelog_section(changelog: str, version: str) -> str:
    """Return the body of the '## [version]' section, without its heading."""
    heading = re.compile(rf"^## \[{re.escape(version)}\][^\n]*\n", re.MULTILINE)
    match = heading.search(changelog)
    if not match:
        raise ReleaseError(f"CHANGELOG.md has no '## [{version}]' section")
    rest = changelog[match.end():]
    following = re.search(r"^## \[", rest, re.MULTILINE)
    body = (rest[: following.start()] if following else rest).strip()
    if not body:
        raise ReleaseError(f"CHANGELOG.md section [{version}] is empty")
    return body


def _match(pattern: str, path: Path):
    if not path.exists():
        return None
    found = re.search(pattern, path.read_text(), re.MULTILINE)
    return found.group(1) if found else None


def declared_versions(root: Path = ROOT) -> dict:
    """The version each file declares (None if a file or its version is missing)."""
    plugin = json.loads((root / ".claude-plugin" / "plugin.json").read_text())["version"]
    versions = {
        "plugin.json": plugin,
        "pyproject.toml": _match(r'^version\s*=\s*"([^"]+)"', root / "pyproject.toml"),
        "setup.py": _match(r'^\s*version\s*=\s*"([^"]+)"', root / "setup.py"),
    }
    marketplace = root / ".claude-plugin" / "marketplace.json"
    plugins = json.loads(marketplace.read_text()).get("plugins", []) if marketplace.exists() else []
    versions["marketplace.json"] = next(
        (p.get("version") for p in plugins if p.get("name") == "agent-memory"), None)
    return versions


def release_notes(version: str, root: Path = ROOT) -> str:
    if not VERSION_RE.match(version):
        raise ReleaseError(f"not a version like 1.2.3: {version!r}")
    mismatched = {f: v for f, v in declared_versions(root).items() if v != version}
    if mismatched:
        found = ", ".join(f"{f} says {v}" for f, v in mismatched.items())
        raise ReleaseError(f"version {version} does not match the files: {found}")
    return INTRO + "\n" + changelog_section((root / "CHANGELOG.md").read_text(), version) + "\n"


def main(argv: list) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    try:
        sys.stdout.write(release_notes(argv[1]))
    except ReleaseError as e:
        print(f"release_notes: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
