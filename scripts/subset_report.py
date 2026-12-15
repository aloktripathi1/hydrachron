"""Report every system on one fixed question subset, from prediction files that already exist (no LLM calls).

    python scripts/subset_report.py --split test --ids-file subsets/test500.txt --out results/test500

Systems that ran on the whole split are filtered to the subset's ids; systems that ran only on the subset are read as
they are. All of them are then scored and compared on the same questions, with the paired McNemar test."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tenure.data import load_ids  # noqa: E402
from tenure.report import ORDER, write_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ids = set(load_ids(a.ids_file))
    full, out = ROOT / "results" / a.split, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    ingest = json.loads((full / "ingest.json").read_text()) if (full / "ingest.json").exists() else {}
    for name in ORDER:
        rows = []
        for src in (out / f"{name}.sub.jsonl", out / f"{name}.jsonl", full / f"{name}.jsonl"):
            if src.exists():
                rows = [r for r in map(json.loads, src.open()) if r["qid"] in ids]
                if rows:
                    break
        if rows:
            (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(write_report(out, ingest))


if __name__ == "__main__":
    main()
