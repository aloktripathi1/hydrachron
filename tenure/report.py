"""Turn prediction files into the results table: accuracy, abstention, cost and latency, with intervals and tests."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .ontology import BY_PID
from .scoring import bootstrap_ci, is_unanswerable, mcnemar, percentile, score_one
from .timeparse import parse_window

ORDER = ["vector", "hybrid", "vector_entity", "gold_page", "graph", "graph_llm_time", "graph_strict", "graph_no_abstain", "graph_llm_parse", "graph_rank_only", "graph_oracle"]
LABELS = {
    "vector": "Vector RAG (dense top-k)",
    "hybrid": "Hybrid RAG (BM25 + dense + rerank)",
    "vector_entity": "Vector RAG, routed to the subject's page",
    "gold_page": "Gold page in context (reading ceiling)",
    "graph": "**HydraChron (SelfGraph)**",
    "graph_llm_time": "Ablation: graph timeline, LLM does the dates",
    "graph_strict": "Ablation: strict abstention (no page check before refusing)",
    "graph_no_abstain": "Ablation: no abstention, fall back to RAG",
    "graph_rank_only": "Ablation: no LLM choice among overlapping stints, graph ranking only",
    "graph_llm_parse": "Ablation: LLM parses every question (default: templates first, LLM only on no match)",
    "graph_oracle": "Gold graph (annotated facts, graph ceiling)",
}
ORACLE = {"gold_page", "graph_oracle"}


def load_preds(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open()]


def summarise(preds: list[dict], ingest: dict | None = None) -> dict[str, Any]:
    n = len(preds)
    em = [p["em"] for p in preds]
    f1 = [p["f1"] for p in preds]
    unans = [p for p in preds if p["unanswerable"]]
    ans = [p for p in preds if not p["unanswerable"]]
    abstained = [p for p in preds if p["answer"].strip() == ""]
    cost = [p["usage"]["cost_usd"] for p in preds]
    lat = [p["latency_s"] for p in preds]
    ingest_cost = (ingest or {}).get("cost_usd", 0.0)
    ingest_n = (ingest or {}).get("amortized_over") or n
    routes: dict[str, int] = defaultdict(int)
    for p in preds:
        routes[p.get("route") or "?"] += 1
    lo, hi = bootstrap_ci(em)
    return {
        "n": n,
        "em": 100 * sum(em) / n,
        "em_ci": [100 * lo, 100 * hi],
        "f1": 100 * sum(f1) / n,
        "em_answerable": 100 * sum(p["em"] for p in ans) / max(1, len(ans)),
        "abstain_recall": 100 * sum(1 for p in unans if p["answer"].strip() == "") / max(1, len(unans)),
        "abstain_precision": 100 * sum(1 for p in abstained if p["unanswerable"]) / max(1, len(abstained)),
        "query_cost_per_q": sum(cost) / n,
        "ingest_cost": ingest_cost,
        "total_cost_per_q": sum(cost) / n + ingest_cost / ingest_n,
        "tokens_per_q": sum(p["usage"]["prompt_tokens"] + p["usage"]["completion_tokens"] for p in preds) / n,
        "llm_calls_per_q": sum(p["usage"]["calls"] for p in preds) / n,
        "latency_p50": percentile(lat, 0.5),
        "latency_p95": percentile(lat, 0.95),
        "routes": dict(routes),
    }


def slices(preds: list[dict]) -> dict[str, dict[str, float]]:
    """EM by time-expression kind and by relation group (KYC relations vs the rest)."""
    out: dict[str, dict[str, list[int]]] = {"time": defaultdict(list), "relation": defaultdict(list)}
    for p in preds:
        w = parse_window(p["question"])
        out["time"][w.kind if w else "none"].append(p["em"])
        rel = BY_PID.get(p["pid"])
        out["relation"]["kyc" if rel and rel.kyc else "other"].append(p["em"])
        out["relation"][rel.name if rel else p["pid"]].append(p["em"])
    return {k: {kk: round(100 * sum(v) / len(v), 1) for kk, v in d.items() if v} for k, d in out.items()}


def write_report(split_dir: Path, ingest: dict[str, dict]) -> str:
    systems = [s for s in ORDER if (split_dir / f"{s}.jsonl").exists()]
    preds = {s: load_preds(split_dir / f"{s}.jsonl") for s in systems}
    summary = {s: summarise(preds[s], ingest.get(s)) for s in systems}
    # paired tests against the best non-oracle baseline, on the same questions
    baselines = [s for s in systems if s in ("vector", "hybrid", "vector_entity")]
    tests = {}
    if "graph" in preds and baselines:
        best = max(baselines, key=lambda s: summary[s]["em"])
        common = {p["qid"] for p in preds["graph"]} & {p["qid"] for p in preds[best]}
        a = [p["em"] for p in sorted(preds[best], key=lambda p: p["qid"]) if p["qid"] in common]
        b = [p["em"] for p in sorted(preds["graph"], key=lambda p: p["qid"]) if p["qid"] in common]
        tests = {"graph_vs": best, **mcnemar(a, b)}
    report = {"summary": summary, "slices": {s: slices(preds[s]) for s in systems}, "significance": tests}
    (split_dir / "metrics.json").write_text(json.dumps(report, indent=2))

    lines = [
        f"| System | EM | 95% CI | F1 | EM (answerable) | Abstain recall | $/question (query) | $/question (incl. build) | p50 s | p95 s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in systems:
        m = summary[s]
        tag = " (oracle)" if s in ORACLE else ""
        lines.append(
            f"| {LABELS.get(s, s)}{tag} | {m['em']:.1f} | {m['em_ci'][0]:.1f}-{m['em_ci'][1]:.1f} | {m['f1']:.1f} | "
            f"{m['em_answerable']:.1f} | {m['abstain_recall']:.1f} | {m['query_cost_per_q']:.5f} | {m['total_cost_per_q']:.5f} | "
            f"{m['latency_p50']:.2f} | {m['latency_p95']:.2f} |"
        )
    if tests:
        lines.append("")
        lines.append(
            f"Paired exact McNemar test, HydraChron vs {tests['graph_vs']}: HydraChron right and baseline wrong on "
            f"{tests['b_only']} questions, the reverse on {tests['a_only']}; p = {tests['p_value']:.2e}."
        )
    table = "\n".join(lines)
    (split_dir / "RESULTS.md").write_text(f"# Results: {split_dir.name}\n\n{table}\n")
    return table
