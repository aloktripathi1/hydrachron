"""The spend guard: persisted running total, a hard cap that raises before a call, and free cached replies."""

from types import SimpleNamespace

import pytest

from tenure import llm

MODEL = "openrouter/mistralai/mistral-small-3.2-24b-instruct"


def _resp(cost=None, ptok=1000, ctok=100):
    usage = SimpleNamespace(prompt_tokens=ptok, completion_tokens=ctok, cost=cost)
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Answer: x"))], usage=usage)


@pytest.fixture
def guard(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_spend", llm._Spend(tmp_path / "spend.json"))
    monkeypatch.setattr(llm, "_cache", llm._Cache(tmp_path / "llm.sqlite"))
    monkeypatch.setenv("MAX_SPEND_USD", "0.01")
    calls = []

    async def fake(**kw):
        calls.append(kw)
        return _resp(cost=0.004)

    import litellm

    monkeypatch.setattr(litellm, "acompletion", fake)
    return calls


async def test_reported_cost_is_summed_and_persisted(guard, tmp_path):
    r = await llm.complete(MODEL, "s", "u1")
    assert r.usage.cost_usd == 0.004 and not r.cached
    await llm.complete(MODEL, "s", "u2")
    assert llm._spend.total() == pytest.approx(0.008)
    assert llm._Spend(tmp_path / "spend.json").total() == pytest.approx(0.008)  # survives a new process


async def test_cached_calls_are_free(guard):
    await llm.complete(MODEL, "s", "same")
    before = llm._spend.total()
    again = await llm.complete(MODEL, "s", "same")
    assert again.cached and llm._spend.total() == before and len(guard) == 1


async def test_cap_raises_before_the_call(guard, monkeypatch):
    await llm.complete(MODEL, "s", "a")
    await llm.complete(MODEL, "s", "b")  # total 0.008
    monkeypatch.setenv("MAX_SPEND_USD", "0.0081")
    with pytest.raises(llm.SpendLimitExceeded):
        await llm.complete(MODEL, "s", "c" * 30000)  # its pessimistic estimate (about $0.0009) crosses the cap
    assert len(guard) == 2  # the third call never left


async def test_price_table_used_when_no_cost_reported(guard, monkeypatch):
    import litellm

    async def no_cost(**kw):
        return _resp(cost=None, ptok=1_000_000, ctok=0)

    monkeypatch.setattr(litellm, "acompletion", no_cost)
    monkeypatch.setenv("MAX_SPEND_USD", "5")
    r = await llm.complete(MODEL, "s", "z")
    assert r.usage.cost_usd == pytest.approx(0.075)
