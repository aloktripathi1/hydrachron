"""One LLM entry point for every system, with a disk cache and per-call cost and latency accounting.

Every system (baselines, the graph's extraction, question parsing and fallback) calls ``complete``. Calls are cached
by (model, messages, temperature, json flag), so ``make eval`` reruns from the cache bit for bit and costs nothing;
the cache stores each call's original token usage, dollar cost (litellm's price table) and latency, and reports
replay those. Delete ``.cache/llm.sqlite`` (``make clean-cache``) to pay for fresh calls.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CACHE_PATH = Path(os.environ.get("TENURE_CACHE", Path(__file__).resolve().parent.parent / ".cache")) / "llm.sqlite"


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0

    def add(self, other: Usage) -> None:
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cost_usd += other.cost_usd
        self.latency_s += other.latency_s

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Reply:
    text: str
    usage: Usage = field(default_factory=Usage)
    cached: bool = False

    def json(self) -> Any:
        return parse_json(self.text)


def parse_json(text: str) -> Any:
    """Parse a JSON object from a model reply, tolerating code fences and leading prose."""
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if fence:
        s = fence.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start = min([i for i in (s.find("{"), s.find("[")) if i >= 0], default=-1)
        if start < 0:
            raise
        end = max(s.rfind("}"), s.rfind("]"))
        return json.loads(s[start : end + 1])


class _Cache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, reply TEXT)")
        self._lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT reply FROM calls WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO calls VALUES (?, ?)", (key, json.dumps(value)))
            self._db.commit()


_cache: _Cache | None = None
_gates: dict[str, asyncio.Semaphore] = {}


def _get_cache() -> _Cache:
    global _cache
    if _cache is None:
        _cache = _Cache(CACHE_PATH)
    return _cache


def _gate(model: str) -> asyncio.Semaphore:
    if model not in _gates:
        _gates[model] = asyncio.Semaphore(int(os.environ.get("TENURE_CONCURRENCY", "8")))
    return _gates[model]


async def complete(
    model: str,
    system: str,
    user: str,
    *,
    json_mode: bool = False,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    retries: int = 4,
) -> Reply:
    """Run one chat completion through litellm, or replay it from the cache."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    key = hashlib.sha256(json.dumps([model, messages, temperature, json_mode, max_tokens]).encode()).hexdigest()
    hit = _get_cache().get(key)
    if hit is not None:
        return Reply(hit["text"], Usage(**hit["usage"]), cached=True)
    if model.startswith("fake/"):
        raise RuntimeError(f"no cached reply for offline model {model}; tests must register replies first")
    import litellm

    litellm.suppress_debug_info = True
    kwargs: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    delay = 2.0
    async with _gate(model):
        for attempt in range(retries + 1):
            try:
                t0 = time.perf_counter()
                resp = await litellm.acompletion(**kwargs)
                latency = time.perf_counter() - t0
                break
            except Exception as exc:  # rate limits, timeouts, transient 5xx; bad keys and bad requests fail at once
                fatal = any(k in type(exc).__name__ for k in ("Authentication", "BadRequest", "NotFound", "Permission"))
                fatal = fatal or any(k in str(exc).lower() for k in ("missing credentials", "api key", "api_key"))
                if attempt == retries or fatal:
                    raise
                await asyncio.sleep(delay)
                delay *= 2
                last = exc  # noqa: F841
    text = resp.choices[0].message.content or ""
    u = getattr(resp, "usage", None)
    try:
        cost = float(litellm.completion_cost(completion_response=resp))
    except Exception:
        cost = 0.0
    usage = Usage(
        calls=1,
        prompt_tokens=int(getattr(u, "prompt_tokens", 0) or 0),
        completion_tokens=int(getattr(u, "completion_tokens", 0) or 0),
        cost_usd=cost,
        latency_s=latency,
    )
    _get_cache().put(key, {"text": text, "usage": usage.as_dict()})
    return Reply(text, usage)


def register_fake(model: str, system: str, user: str, text: str, *, json_mode: bool = False, max_tokens: int = 2048) -> None:
    """Seed the cache with a reply, so offline tests can drive code that calls ``complete``."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    key = hashlib.sha256(json.dumps([model, messages, 0.0, json_mode, max_tokens]).encode()).hexdigest()
    _get_cache().put(key, {"text": text, "usage": Usage(calls=1).as_dict()})
