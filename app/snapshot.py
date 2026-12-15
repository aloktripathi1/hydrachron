"""The demo's graph: a SelfGraph snapshot that restores into embedded Kuzu, so the app needs no LLM and no dataset.

    python -m app.snapshot export --namespace timeqa-test-oracle --source gold      # from a built graph in .cache/kuzu
    python -m app.snapshot export --namespace timeqa-test --source extracted --model <litellm model>
    python -m app.snapshot pages --split test                                        # page text for source sentences
    python -m app.snapshot restore                                                   # snapshot -> .cache/hydrachron.kuzu
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SNAPSHOT = DATA / "snapshot.json.gz"
PAGES = DATA / "pages.json.gz"
META = DATA / "meta.json"
KUZU = Path(os.environ.get("HYDRACHRON_KUZU", Path(__file__).resolve().parent.parent / ".cache" / "hydrachron.kuzu"))
NAMESPACE = "hydrachron"


async def export(namespace: str, store: str, source: str, model: str | None) -> None:
    from selfgraph import SelfGraph

    from tenure.graph.build import open_store
    from tenure.ontology import schema

    async with SelfGraph(store=open_store(store, namespace), namespace=namespace, schema=schema()) as g:
        rows = await g.export_snapshot()
    with gzip.open(SNAPSHOT, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(rows, f)
    meta = {"source": source, "model": model, "namespace": namespace, "rows": len(rows)}
    META.write_text(json.dumps(meta, indent=2))
    print(f"snapshot: {len(rows)} rows, {SNAPSHOT.stat().st_size / 1e6:.1f} MB; {meta}")


def write_pages(split: str) -> None:
    from tenure.data import load_split

    _, pages = load_split(split)
    with gzip.open(PAGES, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump({pid: {"title": p.title, "text": p.text} for pid, p in pages.items()}, f)
    print(f"pages: {len(pages)}, {PAGES.stat().st_size / 1e6:.1f} MB")


async def restore(path: Path = KUZU, force: bool = False) -> Path:
    """Load the snapshot into an embedded Kuzu file (skipped when it is already there)."""
    from selfgraph import KuzuStore, SelfGraph

    from tenure.ontology import schema

    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    rows = json.load(gzip.open(SNAPSHOT, "rt", encoding="utf-8"))
    async with SelfGraph(store=KuzuStore(str(path)), namespace=NAMESPACE, schema=schema()) as g:
        counts = await g.import_snapshot(rows)
    print(f"restored {counts} into {path}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--namespace", required=True)
    e.add_argument("--store", default="kuzu")
    e.add_argument("--source", choices=["gold", "extracted"], required=True)
    e.add_argument("--model")
    pg = sub.add_parser("pages")
    pg.add_argument("--split", default="test")
    r = sub.add_parser("restore")
    r.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "export":
        asyncio.run(export(a.namespace, a.store, a.source, a.model))
    elif a.cmd == "pages":
        write_pages(a.split)
    else:
        asyncio.run(restore(force=a.force))


if __name__ == "__main__":
    main()
