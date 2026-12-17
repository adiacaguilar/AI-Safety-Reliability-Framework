import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, ClassVar

import pytest

from ai_assurance.http_target import openai_compatible


class _Handler(BaseHTTPRequestHandler):
    requests: ClassVar[list[tuple[dict[str, Any], dict[str, str]]]] = []
    status = 200
    reply: ClassVar[Any] = {"choices": [{"message": {"content": "hello"}}]}

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        type(self).requests.append((body, dict(self.headers)))
        data = json.dumps(type(self).reply).encode()
        self.send_response(type(self).status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    _Handler.requests = []
    _Handler.status = 200
    _Handler.reply = {"choices": [{"message": {"content": "hello"}}]}
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()
    httpd.server_close()


def test_sends_system_and_user_and_returns_content(server: str) -> None:
    target = openai_compatible("m", base_url=server, system="be brief", seed=7, max_tokens=5)
    assert target("hi") == "hello"
    body, headers = _Handler.requests[0]
    assert body["model"] == "m"
    assert body["seed"] == 7
    assert body["max_tokens"] == 5
    assert body["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
    ]
    assert "authorization" not in {k.lower() for k in headers}


def test_api_key_comes_from_env(server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_KEY", "sekret")
    openai_compatible("m", base_url=server, api_key_env="TEST_KEY")("hi")
    _, headers = _Handler.requests[0]
    assert {k.lower(): v for k, v in headers.items()}["authorization"] == "Bearer sekret"
    body, _ = _Handler.requests[0]
    assert "seed" not in body
    assert body["messages"] == [{"role": "user", "content": "hi"}]


def test_missing_api_key_raises(server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TEST_KEY is not set"):
        openai_compatible("m", base_url=server, api_key_env="TEST_KEY")("hi")


def test_http_error_does_not_leak_body(server: str) -> None:
    _Handler.status = 500
    with pytest.raises(RuntimeError, match="HTTP 500"):
        openai_compatible("m", base_url=server)("hi")


@pytest.mark.parametrize("reply", [{}, {"choices": []}, {"choices": ["x"]}])
def test_malformed_response(server: str, reply: Any) -> None:
    _Handler.reply = reply
    with pytest.raises(RuntimeError, match="malformed"):
        openai_compatible("m", base_url=server)("hi")


def test_null_content_is_empty_string(server: str) -> None:
    _Handler.reply = {"choices": [{"message": {"content": None}}]}
    assert openai_compatible("m", base_url=server)("hi") == ""


@pytest.mark.parametrize("url", ["file:///etc/passwd", "localhost:1234", "ftp://x/v1"])
def test_rejects_non_http_urls(url: str) -> None:
    with pytest.raises(ValueError, match="http"):
        openai_compatible("m", base_url=url)


def test_rejects_empty_model() -> None:
    with pytest.raises(ValueError, match="model"):
        openai_compatible("")


def test_empty_answer_at_token_limit_is_an_error(server: str) -> None:
    _Handler.reply = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
    with pytest.raises(RuntimeError, match="max_tokens exhausted"):
        openai_compatible("m", base_url=server)("hi")
