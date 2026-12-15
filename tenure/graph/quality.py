"""How good is the extracted graph? Compare extracted stints with TimeQA's crowd-annotated facts for the same pages.

A gold stint is recovered when the graph holds a stint of the same relation, with a matching object (official
token-F1 >= 0.5 on the names) and overlapping time. Interval IoU is reported over recovered stints.

    python -m tenure.graph.quality --split dev --namespace timeqa-dev
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..data import load_annotations
from ..ontology import BY_PID
from ..scoring import compute_f1
from ..timeparse import Interval
from .stints import normalise

ROOT = Path(__file__).resolve().parents[2]


def iou(a: Interval, b: Interval) -> float:
    inter = a.overlap_months(b)
    union = a.overlap_months(Interval(None, None)) + b.overlap_months(Interval(None, None)) - inter
    return inter / union if union else 0.0


def evaluate(split: str, namespace: str, directory: str | None = None, ids_file: str | None = None) -> dict:
    gold = load_annotations(split)
    pred: dict[tuple[str, str], list[dict]] = {}
    for line in (ROOT / "results" / (directory or split) / f"stints-{namespace}.jsonl").open():
        s = json.loads(line)
        pred.setdefault((s["page_id"], s["relation"]), []).append(s)
    covered = {page for page, _ in pred}
    if ids_file:  # a corpus subset is scored on the pages behind its questions, including pages that yielded no stint
        from ..data import load_ids, load_split

        covered = set(load_split(split, ids=load_ids(ids_file), corpus="questions")[1])
    gold = [g for g in gold if g.page_id in covered]
    pages = {g.page_id for g in gold}
    found, ious = 0, []
    for g in gold:
        rel = BY_PID.get(g.pid)
        gs = normalise("x", g.page_id, rel.name if rel else g.pid, g.obj, start=g.start, end=g.end, end_basis="stated")
        if gs is None or rel is None:
            continue
        best = 0.0
        for p in pred.get((g.page_id, rel.name), []):
            names = [p["obj"], *p.get("aliases", [])]
            if max(compute_f1(g.obj, n) for n in names) >= 0.5 and gs.interval.overlaps(Interval(p["start"], p["end"])):
                best = max(best, iou(gs.interval, Interval(p["start"], p["end"])))
        if best > 0:
            found += 1
            ious.append(best)
    extracted = sum(len(v) for (page, _), v in pred.items() if page in pages)
    return {
        "gold_stints": len(gold),
        "recovered": found,
        "recall": round(100 * found / max(1, len(gold)), 1),
        "extracted_stints_on_annotated_pages": extracted,
        "mean_iou_recovered": round(sum(ious) / max(1, len(ious)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--namespace")
    ap.add_argument("--ids-file", help="score only the pages behind these question ids")
    ap.add_argument("--dir", help="results subdirectory holding the stints file (default: the split name)")
    a = ap.parse_args()
    print(json.dumps(evaluate(a.split, a.namespace or f"timeqa-{a.split}", a.dir, a.ids_file), indent=2))


if __name__ == "__main__":
    main()
