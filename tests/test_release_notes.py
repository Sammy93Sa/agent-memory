"""scripts/release_notes.py builds release notes from CHANGELOG.md."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from release_notes import ReleaseError, changelog_section, release_notes  # noqa: E402

CHANGELOG = """# Changelog

## [0.2.0] - 2027-01-01

### Added
- New thing.

## [0.1.0] - 2026-12-07

### Fixed
- Old bug.
"""


def make_repo(tmp_path, version="0.2.0", changelog=CHANGELOG):
    (tmp_path / ".claude-plugin").mkdir()
    (tmp_path / ".claude-plugin" / "plugin.json").write_text(json.dumps({"version": version}))
    (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "x"\nversion = "{version}"\n')
    (tmp_path / "setup.py").write_text(f'setup(\n    name="x",\n    version="{version}",\n)\n')
    (tmp_path / ".claude-plugin" / "marketplace.json").write_text(json.dumps(
        {"plugins": [{"name": "agent-memory", "version": version}]}))
    (tmp_path / "CHANGELOG.md").write_text(changelog)
    return tmp_path


def test_section_stops_at_next_version():
    assert changelog_section(CHANGELOG, "0.2.0") == "### Added\n- New thing."
    assert changelog_section(CHANGELOG, "0.1.0") == "### Fixed\n- Old bug."


def test_notes_have_install_and_changes(tmp_path):
    notes = release_notes("0.2.0", make_repo(tmp_path))
    assert "claude plugin marketplace add Sammy93Sa/agent-memory" in notes
    assert "- New thing." in notes and "Old bug" not in notes


@pytest.mark.parametrize("version,error", [
    ("0.3.0", "does not match"),       # files say 0.2.0
    ("v0.2.0", "not a version"),
    ("0.2.0; rm -rf /", "not a version"),
])
def test_rejects_bad_versions(tmp_path, version, error):
    with pytest.raises(ReleaseError, match=error):
        release_notes(version, make_repo(tmp_path))


@pytest.mark.parametrize("stale", ["setup.py", "marketplace.json"])
def test_every_version_file_is_checked(tmp_path, stale):
    repo = make_repo(tmp_path)
    if stale == "setup.py":
        (repo / "setup.py").write_text('setup(\n    version="0.1.0",\n)\n')
    else:
        (repo / ".claude-plugin" / "marketplace.json").write_text(json.dumps(
            {"plugins": [{"name": "agent-memory", "version": "0.1.0"}]}))
    with pytest.raises(ReleaseError, match=f"{stale} says 0.1.0"):
        release_notes("0.2.0", repo)


def test_missing_section(tmp_path):
    with pytest.raises(ReleaseError, match="no '## \\[0.2.0\\]'"):
        release_notes("0.2.0", make_repo(tmp_path, changelog="# Changelog\n"))


def test_real_repo_notes_for_current_version():
    """The repository's own files agree, so the workflow can release the current version."""
    version = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())["version"]
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "release_notes.py"), version],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "## " not in out.stdout.split("```")[0]  # no stray headings before the install block
    assert "### Added" in out.stdout
