"""Tests for the minimal .env loader."""

import os

from src.env import load_dotenv


def test_parses_formats_and_never_overrides(monkeypatch, tmp_path):
    for k in ["A", "B", "C", "D", "KEEP"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KEEP", "from-env")
    env = tmp_path / ".env"
    env.write_text(
        "# comment\n"
        "\n"
        "A=plain\n"
        "export B = spaced \n"
        'C="double quoted # not a comment"\n'
        "D='single'\n"
        "KEEP=from-file\n"
        "not a pair\n"
    )
    loaded = load_dotenv([env])
    assert sorted(loaded) == ["A", "B", "C", "D"]
    assert os.environ["A"] == "plain"
    assert os.environ["B"] == "spaced"
    assert os.environ["C"] == "double quoted # not a comment"
    assert os.environ["D"] == "single"
    assert os.environ["KEEP"] == "from-env"


def test_missing_file_is_ignored(tmp_path):
    assert load_dotenv([tmp_path / "nope.env"]) == []
