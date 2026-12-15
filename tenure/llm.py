"""One LLM entry point for every system, with a disk cache and per-call cost and latency accounting.

Every system (baselines, the graph's extraction, question parsing and fallback) calls ``complete``. Calls are cached
by (model, messages, temperature, json flag), so ``make eval`` reruns from the cache bit for bit and costs nothing;
the cache stores each call's original token usage, dollar cost (as reported by OpenRouter, else tokens times the price in configs/default.yaml) and latency, and reports
replay those. Delete ``.cache/llm.sqlite`` (``make clean-cache``) to pay for fresh calls.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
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

CACHE_DIR = Path(os.environ.get("TENURE_CACHE", Path(__file__).resolve().parent.parent / ".cache"))
CACHE_PATH = CACHE_DIR / "llm.sqlite"
SPEND_PATH = CACHE_DIR / "spend.json"
CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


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


class SpendLimitExceeded(RuntimeError):
    """Raised before a call that could push total spend over MAX_SPEND_USD. Never swallowed by the eval loop."""


def max_spend() -> float:
    return float(os.environ.get("MAX_SPEND_USD", "1.8"))


def _price(model: str) -> tuple[float, float]:
    """(prompt, completion) USD per token from configs/default.yaml; a pessimistic default for unknown models."""
    import yaml

    try:
        table = yaml.safe_load(CONFIG_PATH.read_text()).get("prices", {})
    except Exception:
        table = {}
    p = table.get(model.removeprefix("openrouter/"))
    return (p["prompt"] / 1e6, p["completion"] / 1e6) if p else (1.0 / 1e6, 4.0 / 1e6)


class _Spend:
    """Running dollar total persisted in .cache/spend.json, shared by every process that uses this cache directory.

    Reads and writes happen under an exclusive file lock, so several eval processes cannot clobber each other.
    ``reserve`` books a pessimistic cost for a call before it goes out (so concurrent calls in this process cannot
    jointly overshoot) and ``settle`` replaces the booking with the cost the provider reported. Cached replies never
    touch it. ``resync`` rebuilds the total from the cache, which holds the cost of every paid call."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._inflight = 0.0
        self.session = 0.0
        self.session_calls = 0

    @contextlib.contextmanager
    def _file_lock(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix(".lock"), "w") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except Exception:
            return {}

    def total(self) -> float:
        return float(self._read().get("total_usd", 0.0))

    def _write(self, total: float, calls_delta: int = 0) -> None:
        calls = int(self._read().get("calls", 0))
        tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"total_usd": round(total, 6), "calls": calls + calls_delta, "cap_usd": max_spend()}, indent=1))
        tmp.replace(self.path)

    def reserve(self, est: float) -> None:
        with self._lock, self._file_lock():
            if self.total() + self._inflight + est > max_spend():
                raise SpendLimitExceeded(
                    f"spend ${self.total():.4f} (+${self._inflight + est:.4f} in flight and next call) would exceed "
                    f"MAX_SPEND_USD=${max_spend():.2f}; raise it or reuse the cache"
                )
            self._inflight += est

    def settle(self, est: float, actual: float) -> None:
        with self._lock, self._file_lock():
            self._inflight = max(0.0, self._inflight - est)
            self._write(self.total() + actual, 1)
            self.session += actual
            self.session_calls += 1

    def release(self, est: float) -> None:
        with self._lock:
            self._inflight = max(0.0, self._inflight - est)

    def resync(self, cache_path: Path) -> float:
        """Set the total to the sum of the costs recorded in the call cache (every cached reply was paid for once)."""
        db = sqlite3.connect(str(cache_path))
        total, calls = 0.0, 0
        for (reply,) in db.execute("SELECT reply FROM calls"):
            total += float(json.loads(reply)["usage"].get("cost_usd", 0.0))
            calls += 1
        with self._file_lock():
            tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"total_usd": round(total, 6), "calls": calls, "cap_usd": max_spend()}, indent=1))
            tmp.replace(self.path)
        return total


_spend = _Spend(SPEND_PATH)


def spend_report(label: str = "") -> str:
    return (
        f"spend{' after ' + label if label else ''}: ${_spend.total():.4f} of ${max_spend():.2f} cap "
        f"(this run ${_spend.session:.4f}, {_spend.session_calls} paid calls)"
    )


def _estimate_call(model: str, messages: list[dict], max_tokens: int, expected_out: int) -> float:
    """Pessimistic cost of one call: prompt at ~3 characters per token, completion at the larger of the expected
    reply length and a quarter of max_tokens."""
    pin, pout = _price(model)
    prompt_tokens = sum(len(m["content"]) for m in messages) / 3.0 + 20
    return prompt_tokens * pin + max(expected_out, max_tokens // 4) * pout


def _reported_cost(resp: Any, usage: Any, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """OpenRouter's own per-call cost when the response carries it, else tokens times the configured price."""
    for src in (usage, getattr(usage, "model_extra", None) or {}):
        v = src.get("cost") if isinstance(src, dict) else getattr(src, "cost", None)
        if isinstance(v, (int, float)) and v > 0:
            return float(v)
    pin, pout = _price(model)
    return prompt_tokens * pin + completion_tokens * pout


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
    if model.startswith("openrouter/"):
        kwargs["extra_body"] = {"usage": {"include": True}}  # OpenRouter then reports the dollar cost of each call
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    delay = 2.0
    est = _estimate_call(model, messages, max_tokens, expected_out=300)
    async with _gate(model):
        for attempt in range(retries + 1):
            _spend.reserve(est)
            try:
                t0 = time.perf_counter()
                resp = await litellm.acompletion(**kwargs)
                latency = time.perf_counter() - t0
                break
            except Exception as exc:
                _spend.release(est)
                # rate limits, timeouts, transient 5xx are retried; bad keys and bad requests fail at once
                fatal = any(k in type(exc).__name__ for k in ("Authentication", "BadRequest", "NotFound", "Permission"))
                fatal = fatal or any(k in str(exc).lower() for k in ("missing credentials", "api key", "api_key"))
                if attempt == retries or fatal:
                    raise
                await asyncio.sleep(delay)
                delay *= 2
                last = exc  # noqa: F841
    text = resp.choices[0].message.content or ""
    u = getattr(resp, "usage", None)
    ptok = int(getattr(u, "prompt_tokens", 0) or 0)
    ctok = int(getattr(u, "completion_tokens", 0) or 0)
    cost = _reported_cost(resp, u, model, ptok, ctok)
    _spend.settle(est, cost)
    usage = Usage(calls=1, prompt_tokens=ptok, completion_tokens=ctok, cost_usd=cost, latency_s=latency)
    _get_cache().put(key, {"text": text, "usage": usage.as_dict()})
    return Reply(text, usage)


def register_fake(model: str, system: str, user: str, text: str, *, json_mode: bool = False, max_tokens: int = 2048) -> None:
    """Seed the cache with a reply, so offline tests can drive code that calls ``complete``."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    key = hashlib.sha256(json.dumps([model, messages, 0.0, json_mode, max_tokens]).encode()).hexdigest()
    _get_cache().put(key, {"text": text, "usage": Usage(calls=1).as_dict()})


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--resync"]:
        print(f"spend resynced from the cache: ${_spend.resync(CACHE_PATH):.4f}")
    else:
        print(spend_report())
