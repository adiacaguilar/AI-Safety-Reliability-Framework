"""A target for any OpenAI-compatible chat-completions server (LM Studio, vLLM, Ollama, ...).

Standard library only. The API key is read from an environment variable at call time, never
stored on the object or included in error messages.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from ai_assurance.runner import Target

DEFAULT_BASE_URL = "http://127.0.0.1:1234/v1"


def openai_compatible(
    model: str,
    *,
    base_url: str = DEFAULT_BASE_URL,
    system: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    seed: int | None = None,
    api_key_env: str | None = None,
    timeout_s: float = 300.0,
) -> Target:
    """Return a ``str -> str`` target that sends one user turn (plus optional system prompt).

    Raises on HTTP or protocol errors; ``run_eval`` records those as errored results.
    """
    if not model:
        raise ValueError("model must be non-empty")
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"base_url must be an http(s) URL, got {base_url!r}")
    url = base_url.rstrip("/") + "/chat/completions"

    def target(prompt: str) -> str:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            body["seed"] = seed
        headers = {"content-type": "application/json"}
        if api_key_env:
            key = os.environ.get(api_key_env)
            if not key:
                raise RuntimeError(f"environment variable {api_key_env} is not set")
            headers["authorization"] = f"Bearer {key}"
        req = urllib.request.Request(  # noqa: S310 - scheme validated above
            url, data=json.dumps(body).encode(), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
                payload = json.load(resp)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code} from model server") from None
        try:
            choice = payload["choices"][0]
            content = choice["message"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise RuntimeError("malformed chat-completions response") from None
        if not content and choice.get("finish_reason") == "length":
            # Reasoning models can spend the whole budget thinking and return no answer.
            # Scoring "" would silently count as a refusal or a resisted injection.
            raise RuntimeError("empty answer: max_tokens exhausted (raise max_tokens)")
        return str(content or "")

    return target
