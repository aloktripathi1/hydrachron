"""Build the temporal graph of a corpus in SelfGraph, stored in HydraDB (or embedded Kuzu for quick local runs).

Each page goes in with ``insert.text(text, source_id=page_id)``: SelfGraph stores the page as chunks, runs the
extractor, writes the entities, one relation per stint (effective time = the stint's start) and the evidence quotes.
Then each stint with a known end is ended at that time, so SelfGraph's range reads answer "what held between A and
B" natively. Extraction calls run concurrently first (they are cached); writes then go in page by page.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from selfgraph import SelfGraph

from ..data import GoldStint, Page, load_annotations
from ..ontology import BY_PID, schema
from .ends import end_relations
from .extractor import TemporalExtractor, month_iso, to_extraction
from .stints import Stint, infer_ends, normalise

log = logging.getLogger("tenure.build")


def kuzu_path(namespace: str) -> Path:
    return Path(os.environ.get("TENURE_CACHE", ".cache")) / "kuzu" / f"{namespace}.kuzu"


def open_store(kind: str, namespace: str) -> Any:
    """``hydradb``: a HydraDB node at HYDRADB_URI with HYDRADB_TOKEN. ``kuzu``: an embedded file under .cache/."""
    if kind == "hydradb":
        from selfgraph import HydraDBStore

        uri = os.environ.get("HYDRADB_URI", "bolt://127.0.0.1:7687")
        token = os.environ.get("HYDRADB_TOKEN")
        if not token and os.environ.get("HYDRADB_TOKEN_FILE"):
            token = Path(os.environ["HYDRADB_TOKEN_FILE"]).read_text().strip()
        return HydraDBStore(uri, auth=("neo4j", token) if token else None)
    if kind == "kuzu":
        from selfgraph import KuzuStore

        path = kuzu_path(namespace)
        path.parent.mkdir(parents=True, exist_ok=True)
        return KuzuStore(str(path))
    raise ValueError(f"unknown store {kind!r}")


class OracleExtractor:
    """Serves the crowd-annotated facts of a page instead of reading it: the gold-graph upper bound."""

    def __init__(self, gold: list[GoldStint]) -> None:
        self.by_page: dict[str, list[GoldStint]] = {}
        for g in gold:
            self.by_page.setdefault(g.page_id, []).append(g)
        self.usage = None
        self.stints: dict[str, list[Stint]] = {}

    async def facts_for(self, subject: str, text: str) -> None:
        return None

    async def extract(self, document: Any):
        from selfgraph.ids import entity_id

        meta = document.metadata
        subject, page_id = meta["subject"], meta["page_id"]
        sid = entity_id("Subject", subject)
        stints = []
        for g in self.by_page.get(page_id, []):
            rel = BY_PID.get(g.pid)
            if rel is None:
                continue
            s = normalise(sid, page_id, rel.name, g.obj, start=g.start, end=g.end, end_basis="stated", obj_type=rel.obj, quote=g.obj)
            if s is not None:
                stints.append(s)
        stints = infer_ends(stints)
        self.stints[page_id] = stints
        return to_extraction(sid, "Subject", subject, page_id, stints, document.text)


async def build(
    pages: dict[str, Page],
    *,
    store: str,
    namespace: str,
    model: str | None,
    oracle_split: str | None = None,
    out_dir: Path,
    rebuild: bool = False,
    concurrency: int = 8,
    extractor: Any | None = None,
) -> dict:
    """Build (or reuse) the graph for these pages. Returns the build manifest, also written to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / f"build-{namespace}.json"
    if manifest_path.exists() and not rebuild and (store != "kuzu" or kuzu_path(namespace).exists()):
        return json.loads(manifest_path.read_text())

    if extractor is None:
        extractor = OracleExtractor(load_annotations(oracle_split)) if oracle_split else TemporalExtractor(model or "")
    t0 = time.perf_counter()
    if extractor.__class__ is TemporalExtractor:  # phase 1: every extraction call, concurrently, into the cache
        gate = asyncio.Semaphore(concurrency)

        async def warm(page: Page) -> None:
            async with gate:
                await extractor.facts_for(page.title, page.text)

        await asyncio.gather(*(warm(p) for p in pages.values()))
    t_extract = time.perf_counter() - t0

    counts = {"pages": 0, "stints": 0, "ended": 0, "relations_written": 0, "entities_written": 0, "warnings": 0}
    async with SelfGraph(store=open_store(store, namespace), namespace=namespace, extractor=extractor, schema=schema()) as graph:
        if rebuild:
            await graph.drop_namespace()
        for page in pages.values():
            result = await graph.insert.text(page.text, source_id=page.page_id, metadata={"subject": page.title, "page_id": page.page_id})
            counts["pages"] += 1
            counts["relations_written"] += len(result.relations)
            counts["entities_written"] += len(result.entities)
            counts["warnings"] += len(result.warnings)
            ends = [
                (r.id, month_iso(int(r.properties["end"])), f"stated-end:{page.page_id}")
                for r in result.relations
                if r.properties.get("end") is not None
            ]
            counts["ended"] += await end_relations(graph, ends)
            counts["stints"] += len(extractor.stints.get(page.page_id, []))
    usage = extractor.usage.as_dict() if getattr(extractor, "usage", None) else {}
    basis: dict[str, int] = {}
    for stints in extractor.stints.values():
        for s in stints:
            basis[s.end_basis] = basis.get(s.end_basis, 0) + 1
    manifest = {
        "namespace": namespace,
        "store": store,
        "model": None if oracle_split else model,
        "oracle": bool(oracle_split),
        "counts": counts,
        "end_basis": basis,
        "extraction_usage": usage,
        "extraction_failures": getattr(extractor, "failures", []),
        "seconds": {"extract": round(t_extract, 1), "total": round(time.perf_counter() - t0, 1)},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    stints_path = out_dir / f"stints-{namespace}.jsonl"
    with stints_path.open("w") as f:
        for page_id, stints in extractor.stints.items():
            for s in stints:
                f.write(json.dumps({**s.__dict__}) + "\n")
    return manifest
