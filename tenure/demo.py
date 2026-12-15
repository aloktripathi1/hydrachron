"""Render answered questions as a self-contained HTML page: answer, path, timeline and source quote.

    python -m tenure.demo --split test --system graph --n 40
"""

from __future__ import annotations

import argparse
import html
import json
import random
from pathlib import Path

from .data import load_split
from .timeparse import fmt

ROOT = Path(__file__).resolve().parent.parent

CSS = """
:root{--bg:#fbfbfa;--card:#fff;--ink:#1c1c1e;--muted:#6b6b70;--line:#e6e6e3;--ok:#1f7a4d;--bad:#b3261e;--accent:#2a5bd7;--win:rgba(42,91,215,.12)}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--card:#1c1c1f;--ink:#ececee;--muted:#9a9aa0;--line:#2c2c30;--win:rgba(120,160,255,.16)}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,Segoe UI,Inter,sans-serif}
main{max-width:920px;margin:0 auto;padding:32px 20px 80px}h1{font-size:26px;margin:0 0 4px}p.lead{color:var(--muted);margin:0 0 24px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin:14px 0}
.q{font-weight:600}.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:8px}
.ans{font-size:17px}.tag{font-size:12px;padding:2px 8px;border-radius:99px;border:1px solid var(--line);color:var(--muted)}
.ok{color:var(--ok);border-color:var(--ok)}.bad{color:var(--bad);border-color:var(--bad)}
.path{font-family:ui-monospace,Menlo,monospace;font-size:13px;color:var(--muted);margin-top:8px;word-break:break-word}
.quote{margin-top:10px;padding:8px 12px;border-left:3px solid var(--accent);color:var(--ink);font-size:14px;background:var(--win)}
svg text{fill:var(--muted);font-size:11px}.why{color:var(--muted);font-size:13px;margin-top:6px}
"""


def timeline_svg(stints: list[dict], window: tuple[int | None, int | None], chosen: str | None) -> str:
    if not stints:
        return ""
    lo = min(s["start"] for s in stints if s["start"] is not None)
    hi = max([s["end"] or s["start"] + 24 for s in stints] + [w for w in window if w is not None])
    lo = min([lo] + [w for w in window if w is not None]) - 12
    hi += 12
    width, row, left = 860, 22, 220
    scale = lambda t: left + (width - left - 10) * (t - lo) / max(1, hi - lo)  # noqa: E731
    h = row * len(stints) + 30
    parts = [f'<svg viewBox="0 0 {width} {h}" width="100%" role="img" aria-label="timeline">']
    wl = scale(window[0]) if window[0] is not None else left
    wr = scale(window[1]) if window[1] is not None else width - 10
    parts.append(f'<rect x="{wl:.1f}" y="0" width="{max(2, wr - wl):.1f}" height="{h - 18}" fill="var(--win)"/>')
    for i, s in enumerate(sorted(stints, key=lambda s: s["start"] or 0)):
        y = 6 + i * row
        x1 = scale(s["start"])
        x2 = scale(s["end"]) if s["end"] is not None else width - 10
        color = "var(--accent)" if s["obj"] == chosen else "var(--muted)"
        dash = ' stroke-dasharray="4 3"' if s["end_basis"] in ("inferred", "open", "ongoing") else ""
        parts.append(f'<text x="0" y="{y + 11}">{html.escape(s["obj"][:34])}</text>')
        parts.append(f'<line x1="{x1:.1f}" y1="{y + 7}" x2="{x2:.1f}" y2="{y + 7}" stroke="{color}" stroke-width="8" stroke-linecap="round"{dash}/>')
    for t in range(lo - lo % 120 + 120, hi, 60):
        x = scale(t)
        parts.append(f'<text x="{x:.1f}" y="{h - 4}" text-anchor="middle">{t // 12}</text>')
    parts.append("</svg>")
    return "".join(parts)


def render(split: str, system: str, n: int, seed: int = 7) -> Path:
    out_dir = ROOT / "results" / split
    preds = [json.loads(line) for line in (out_dir / f"{system}.jsonl").open()]
    ns = f"timeqa-{split}" + ("-oracle" if system == "graph_oracle" else "")
    stints: dict[tuple[str, str], list[dict]] = {}
    for line in (out_dir / f"stints-{ns}.jsonl").open():
        s = json.loads(line)
        stints.setdefault((s["subject_id"], s["relation"]), []).append(s)
    _, pages = load_split(split)
    rng = random.Random(seed)
    shown = [p for p in preds if p["route"] in ("graph", "abstain")]
    rng.shuffle(shown)
    cards = []
    for p in shown[:n]:
        path = (p.get("path") or [{}])[0]
        subj, rel = path.get("subject", ""), path.get("relation", "")
        from .timeparse import parse_window

        w = parse_window(p["question"])
        window = (w.interval.start, w.interval.end) if w else (None, None)
        verdict = '<span class="tag ok">correct</span>' if p["em"] else '<span class="tag bad">wrong</span>'
        answer = html.escape(p["answer"]) if p["answer"] else "<em>No stint holds at that time</em>"
        gold = ", ".join(html.escape(t) for t in p["targets"] if t) or "unanswerable"
        quote = ""
        for e in p.get("evidence") or []:
            if e.get("quote"):
                quote = f'<div class="quote">“{html.escape(e["quote"])}”<br><span class="tag">{html.escape(e["source_id"])}'
                if e.get("start_offset") is not None:
                    quote += f' · chars {e["start_offset"]}-{e["end_offset"]}'
                quote += "</span></div>"
                break
        chain = (
            f'{html.escape(subj)} -{html.escape(rel)} {html.escape(path.get("valid", ""))}→ {html.escape(path.get("object_name", ""))}'
            if p["route"] == "graph"
            else html.escape(p.get("explanation", ""))
        )
        cards.append(
            f'<div class="card"><div class="q">{html.escape(p["question"])}</div>'
            f'<div class="row"><span class="ans">{answer}</span>{verdict}<span class="tag">gold: {gold}</span>'
            f'<span class="tag">{p["route"]}</span></div><div class="path">{chain}</div>'
            f'{timeline_svg(stints.get((subj, rel), []), window, p["answer"])}{quote}</div>'
        )
    doc = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>HydraChron: answers with their path and source</title><style>{CSS}</style></head><body><main>"
        f"<h1>HydraChron</h1><p class='lead'>Every head remembers when.</p><p class='lead'>TimeQA {html.escape(split)} split, system <b>{html.escape(system)}</b>. "
        f"Each card shows the answer, the graph path, the subject's timeline for that relation (shaded: the window asked "
        f"about; dashed: an end the source does not state) and the source quote.</p>{''.join(cards)}</main></body></html>"
    )
    path = out_dir / f"demo-{system}.html"
    path.write_text(doc)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--system", default="graph")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    print(render(a.split, a.system, a.n))


if __name__ == "__main__":
    main()
