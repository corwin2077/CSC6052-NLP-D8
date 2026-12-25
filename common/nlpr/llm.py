"""LLM backends behind one tiny protocol, so pipelines never depend on a vendor SDK.

    backend.complete(messages, model=..., temperature=0.0, max_tokens=1024) -> str

- OpenAICompatibleBackend: any /v1/chat/completions endpoint (OpenAI, OpenRouter, SiliconFlow,
  a local vLLM server ...). API key is read from an environment variable, never from files.
  complete_with_usage() additionally returns the token `usage` block (used by the D8 phase-2 reward).
- MockBackend: deterministic function of the input, for tests and dry runs.
- CachedBackend: wraps any backend; caches by request hash in a JSONL file (saves money,
  makes reruns reproducible). Counts calls for the ledger.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable, Protocol


class Backend(Protocol):
    def complete(self, messages: list[dict], *, model: str, temperature: float = 0.0,
                 max_tokens: int = 1024) -> str: ...


class OpenAICompatibleBackend:
    def __init__(self, base_url: str, api_key_env: str = "OPENAI_API_KEY", timeout: int = 120,
                 max_retries: int = 4, extra_body: dict | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_body = dict(extra_body or {})   # vendor fields, e.g. {"enable_thinking": False}
        self.calls = 0

    def complete(self, messages, *, model, temperature=0.0, max_tokens=1024):
        return self.complete_with_usage(messages, model=model, temperature=temperature, max_tokens=max_tokens)[0]

    def complete_with_usage(self, messages, *, model, temperature=0.0, max_tokens=1024) -> tuple[str, dict]:
        """Like complete(), but also returns the `usage` block ({} if the endpoint omits it)."""
        key = os.environ.get(self.api_key_env, "")
        body = json.dumps({"model": model, "messages": messages, "temperature": temperature,
                           "max_tokens": max_tokens, **self.extra_body}).encode()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read().decode())
                self.calls += 1
                usage = dict(data.get("usage") or {})
                usage["served_model"] = data.get("model", "")      # what the endpoint actually ran
                return data["choices"][0]["message"]["content"] or "", usage
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
                retryable = not isinstance(e, urllib.error.HTTPError) or e.code in (408, 429, 500, 502, 503, 504)
                if attempt == self.max_retries or not retryable:
                    raise
                time.sleep(delay)
                delay *= 2
        raise RuntimeError("unreachable")


class MockBackend:
    """fn(messages, model) -> str. Default echoes a stable hash, useful only for plumbing tests."""

    def __init__(self, fn: Callable[[list[dict], str], str] | None = None):
        self.fn = fn or (lambda m, model: hashlib.md5((model + json.dumps(m)).encode()).hexdigest())
        self.calls = 0

    def complete(self, messages, *, model, temperature=0.0, max_tokens=1024):
        self.calls += 1
        return self.fn(messages, model)

    def complete_with_usage(self, messages, *, model, temperature=0.0, max_tokens=1024):
        return self.complete(messages, model=model, temperature=temperature, max_tokens=max_tokens), {}


class CachedBackend:
    def __init__(self, inner, cache_path: str):
        self.inner = inner
        self.cache_path = cache_path
        self.cache: dict[str, str] = {}
        self.calls = 0      # real calls made (cache misses)
        self.hits = 0
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        d = json.loads(line)
                        self.cache[d["k"]] = d["v"]

    @staticmethod
    def key(messages, model, temperature, max_tokens) -> str:
        return hashlib.sha256(json.dumps([messages, model, temperature, max_tokens],
                                         ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def complete(self, messages, *, model, temperature=0.0, max_tokens=1024):
        k = self.key(messages, model, temperature, max_tokens)
        if k in self.cache:
            self.hits += 1
            return self.cache[k]
        v = self.inner.complete(messages, model=model, temperature=temperature, max_tokens=max_tokens)
        self.calls += 1
        self.cache[k] = v
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")
        return v


def extract_json(text: str):
    """Return the first JSON object or array in a model reply (tolerates ``` fences and prose).

    Scans openers ('{' or '[') left to right, so an array of objects is returned whole.
    """
    t = text
    pairs = {"{": "}", "[": "]"}
    i = 0
    while i < len(t):
        ch = t[i]
        if ch in pairs:
            end = _match(t, i, ch, pairs[ch])
            if end != -1:
                try:
                    return json.loads(t[i:end + 1])
                except json.JSONDecodeError:
                    pass
        i += 1
    raise ValueError(f"no JSON found in: {text[:200]!r}")


def _match(t: str, start: int, opener: str, closer: str) -> int:
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return i
    return -1
