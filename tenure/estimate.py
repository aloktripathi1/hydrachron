"""Estimate the dollar cost of every stage before spending anything.

    python -m tenure.estimate --split test --model openrouter/google/gemini-2.5-flash-lite

Token counts come from the real prompts and pages (tiktoken-style counter; a safety margin covers tokenizer
differences). Output length is the one assumption: reasoning replies are set by ``--answer-out`` and extraction replies
by the gold stint count of each page, times ``--extract-per-stint`` tokens.
"""

from __future__ import annotations

import argparse
import json

import litellm
import yaml

from .data import load_annotations, load_split
from .prompts import ANSWER_SYSTEM, ANSWER_USER, EXTRACT_SYSTEM, EXTRACT_USER, PARSE_SYSTEM, PARSE_USER
from .cli import ROOT


def toks(text: str) -> int:
    return litellm.token_counter(model="gpt-4", text=text)


def estimate(split: str, model: str, answer_out: int, extract_per_stint: int, margin: float, fallback_rate: float, n_q: int | None = None) -> dict:
    cfg = yaml.safe_load(open(ROOT / "configs" / "default.yaml"))
    price = cfg["prices"][model.removeprefix("openrouter/")]
    pin, pout = price["prompt"] / 1e6, price["completion"] / 1e6
    questions, pages = load_split(split)
    n_q = n_q or len(questions)
    gold = load_annotations(split)
    per_page: dict[str, int] = {}
    for g in gold:
        per_page[g.page_id] = per_page.get(g.page_id, 0) + 1

    ex_in = sum(toks(EXTRACT_SYSTEM) + toks(EXTRACT_USER.format(subject=p.title, text=p.text)) for p in pages.values())
    # extraction finds more than the annotated stints: assume 1.5x, plus JSON scaffolding
    ex_out = sum(max(60, int(1.5 * per_page.get(pid, 3) * extract_per_stint) + 60) for pid in pages)
    all_pass = [p for page in pages.values() for p in page.passages]
    avg_pass = sum(toks(p.render()) for p in all_pass[:2000]) / min(2000, len(all_pass))
    rag_in = toks(ANSWER_SYSTEM) + toks(ANSWER_USER.format(context="", question="x" * 160)) + 8 * avg_pass
    parse_in = toks(PARSE_SYSTEM) + toks(PARSE_USER.format(question="x" * 160))
    rows = {
        "extraction (all pages)": (ex_in, ex_out, 1),
        "vector": (rag_in * n_q, answer_out * n_q, 1),
        "hybrid": (rag_in * n_q, answer_out * n_q, 1),
        "graph (parse + fallback share)": ((parse_in + fallback_rate * rag_in) * n_q, (40 + fallback_rate * answer_out) * n_q, 1),
        "vector_entity (500 subsample)": (rag_in * 500, answer_out * 500, 1),
        "gold_page (500 subsample)": ((rag_in + 2500 - 8 * avg_pass) * 500, answer_out * 500, 1),
        "graph_llm_time (500 subsample)": ((parse_in + 400) * 500, (40 + answer_out) * 500, 1),
        "graph_no_abstain (500 subsample)": ((parse_in + 0.3 * rag_in) * 500, (40 + 0.3 * answer_out) * 500, 1),
    }
    out = {}
    for k, (i, o, _) in rows.items():
        i, o = i * margin, o * margin
        out[k] = {"prompt_tokens": int(i), "completion_tokens": int(o), "usd": round(i * pin + o * pout, 3)}
    return {"model": model, "prices_per_mtok": price, "avg_passage_tokens": round(avg_pass), "stages": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", required=True)
    ap.add_argument("--answer-out", type=int, default=250)
    ap.add_argument("--extract-per-stint", type=int, default=70)
    ap.add_argument("--margin", type=float, default=1.15)
    ap.add_argument("--fallback-rate", type=float, default=0.2)
    a = ap.parse_args()
    r = estimate(a.split, a.model, a.answer_out, a.extract_per_stint, a.margin, a.fallback_rate)
    print(json.dumps(r, indent=1))
    core = ["extraction (all pages)", "vector", "hybrid", "graph (parse + fallback share)"]
    print(f"\ncore full-split run (extraction + vector + hybrid + graph): ${sum(r['stages'][k]['usd'] for k in core):.2f}")
    print(f"all stages including 500-question extras:                    ${sum(v['usd'] for v in r['stages'].values()):.2f}")


if __name__ == "__main__":
    main()
