"""Tests for the OpenRouter client, using a fake HTTP transport (no network)."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("openai")
from openai import OpenAI

from src.agents.openrouter import OpenRouterError, chat



class _FakeOpenRouter(BaseHTTPRequestHandler):
    reply = (200, "application/json", b"{}")

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        status, ctype, data = self.reply
        self.send_response(status)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), _FakeOpenRouter)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


@pytest.fixture
def make_client(server):
    def make(status=200, body=None, text=None, content_type="application/json"):
        data = text.encode() if text is not None else json.dumps(body).encode()
        _FakeOpenRouter.reply = (status, content_type, data)
        return OpenAI(
            base_url=f"http://127.0.0.1:{server.server_port}/api/v1",
            api_key="test",
            max_retries=0,
        )

    return make


def completion(content="hi", finish_reason="stop", **choice_extra):
    choice = {"index": 0, "message": {"role": "assistant", "content": content},
              "finish_reason": finish_reason, **choice_extra}
    return {"id": "gen-1", "object": "chat.completion", "created": 0,
            "model": "anthropic/claude-opus-5.5", "choices": [choice]}


def test_success_returns_text(make_client):
    assert chat("hello", client=make_client(body=completion("Hello there"))) == "Hello there"


def test_choice_error_with_partial_text_raises(make_client):
    body = completion("partial ans", finish_reason="error",
                      error={"code": 502, "message": "Provider disconnected"})
    with pytest.raises(OpenRouterError, match="Provider disconnected"):
        chat("hello", client=make_client(body=body))


def test_error_finish_reason_without_message_raises(make_client):
    with pytest.raises(OpenRouterError, match="finish_reason=error"):
        chat("hello", client=make_client(body=completion("partial", finish_reason="error")))


def test_top_level_error_in_200_raises(make_client):
    body = {"error": {"code": 500, "message": "Upstream failed"}}
    with pytest.raises(OpenRouterError, match="Upstream failed"):
        chat("hello", client=make_client(body=body))


def test_invalid_json_raises(make_client):
    with pytest.raises(OpenRouterError, match="Unreadable|Unexpected"):
        chat("hello", client=make_client(text="{not json"))


def test_plain_text_body_raises(make_client):
    with pytest.raises(OpenRouterError, match="Unreadable|Unexpected"):
        chat("hello", client=make_client(text="<html>oops</html>", content_type="text/html"))


@pytest.mark.parametrize("status,match", [(401, "401"), (402, "402"), (404, "Unknown model")])
def test_http_errors_raise(make_client, status, match):
    body = {"error": {"code": status, "message": "nope"}}
    with pytest.raises(OpenRouterError, match=match):
        chat("hello", client=make_client(status=status, body=body))


def test_owned_client_closed_and_injected_client_left_open(make_client, monkeypatch):
    import src.agents.openrouter as mod

    owned = make_client(body=completion())
    monkeypatch.setattr(mod, "get_client", lambda: owned)
    chat("hello")
    assert owned.is_closed()

    owned_fail = make_client(status=401, body={"error": {"message": "bad"}})
    monkeypatch.setattr(mod, "get_client", lambda: owned_fail)
    with pytest.raises(OpenRouterError):
        chat("hello")
    assert owned_fail.is_closed()

    injected = make_client(body=completion())
    chat("hello", client=injected)
    assert not injected.is_closed()


def test_missing_key_raises(monkeypatch, tmp_path):
    import src.agents.openrouter as mod

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(mod, "load_dotenv", lambda: [])  # ignore any real .env
    with pytest.raises(OpenRouterError, match="OPENROUTER_API_KEY"):
        chat("hello")


def test_demo_escapes_control_characters(monkeypatch, capsys):
    import run_openrouter

    monkeypatch.setattr(run_openrouter, "chat", lambda *a, **k: "ok\x1b[2Jdone\nline2")
    monkeypatch.setattr(sys, "argv", ["run_openrouter.py"])
    assert run_openrouter.main() == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\\x1b[2Jdone\nline2" in out

    def boom(*a, **k):
        raise OpenRouterError("bad\x1b]0;title\x07")

    monkeypatch.setattr(run_openrouter, "chat", boom)
    assert run_openrouter.main() == 1
    err = capsys.readouterr().err
    assert "\x1b" not in err and "\x07" not in err and "\\x1b" in err


def test_key_read_from_dotenv(monkeypatch, tmp_path):
    import src.agents.openrouter as mod
    from src.env import load_dotenv

    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=sk-or-from-dotenv\n")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(mod, "load_dotenv", lambda: load_dotenv([tmp_path / ".env"]))
    assert mod.get_client().api_key == "sk-or-from-dotenv"
