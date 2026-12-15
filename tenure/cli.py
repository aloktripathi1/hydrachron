"""``tenure eval``: build what each system needs, answer every question, score, and write the results table.

    tenure eval --split test --systems vector,hybrid,vector_entity,gold_page,graph,graph_oracle
    tenure eval --split dev --limit 200 --systems graph --store kuzu
    tenure ask "Which team did Attaphol Buspakom play for between Apr 1987 and Nov 1988?" --split test
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

from . import llm
from .base import Prediction
from .data import SUBSET_DIR, Question, all_passages, load_ids, load_split, sample_ids
from .scoring import is_unanswerable, score_one

ROOT = Path(__file__).resolve().parent.parent
RAG = {"vector", "hybrid", "vector_entity", "gold_page"}
GRAPH = {"graph", "graph_llm_time", "graph_strict", "graph_no_abstain", "graph_llm_parse", "graph_rank_only", "graph_oracle"}


def load_config(path: str | None, overrides: dict) -> dict:
    cfg = yaml.safe_load(open(path or ROOT / "configs" / "default.yaml"))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


async def run_system(name: str, system, questions: list[Question], out: Path, concurrency: int) -> list[dict]:
    gate = asyncio.Semaphore(concurrency)
    rows: list[dict] = []
    done = 0

    async def one(q: Question) -> None:
        nonlocal done
        async with gate:
            try:
                pred: Prediction = await system.answer(q)
            except llm.SpendLimitExceeded:
                raise  # the budget is a hard stop, not a wrong answer
            except Exception as exc:  # a failed question scores 0 and is reported, never silently dropped
                pred = Prediction(q.qid, "", route="error", explanation=f"{type(exc).__name__}: {exc}")
        em, f1 = score_one(pred.answer, q.targets)
        rows.append({**pred.as_dict(), "question": q.question, "targets": q.targets, "pid": q.pid,
                     "unanswerable": is_unanswerable(q.targets), "em": em, "f1": f1})
        done += 1
        if done % 100 == 0:
            print(f"  {name}: {done}/{len(questions)}", file=sys.stderr)

    await asyncio.gather(*(one(q) for q in questions))
    order = {q.qid: i for i, q in enumerate(questions)}
    rows.sort(key=lambda r: order[r["qid"]])
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    errors = sum(1 for r in rows if r["route"] == "error")
    em = 100 * sum(r["em"] for r in rows) / max(1, len(rows))
    print(f"{name}: EM {em:.1f} on {len(rows)} questions" + (f" ({errors} errors)" if errors else ""), file=sys.stderr)
    print(llm.spend_report(name), file=sys.stderr)
    return rows


async def evaluate(args: argparse.Namespace) -> None:
    from .report import write_report

    cfg = load_config(args.config, {"llm": args.llm, "store": args.store, "parser": args.parser})
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    n_full = len(load_split(args.split)[0])  # the graph is built once per split, so its cost spreads over every question
    ids = load_ids(args.ids_file) if args.ids_file else None
    questions, pages = load_split(args.split, args.limit, ids=ids, corpus=args.corpus)
    # a subset keeps the corpus pooled over the full split unless --corpus questions: retrieval stays as hard as in
    # the full run
    tag = Path(args.ids_file).stem if args.ids_file else (f"{args.split}-{args.limit}" if args.limit else args.split)
    if args.corpus == "questions":
        tag += "-small"
    out_dir = ROOT / "results" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    # the graph depends on the corpus only, so every subset of a split's full corpus shares one build
    graph_tag = tag if args.corpus == "questions" else args.split
    build_dir = ROOT / "results" / graph_tag
    ingest: dict[str, dict] = {}
    print(f"{args.split}: {len(questions)} questions, {len(pages)} pages pooled", file=sys.stderr)

    rag = [s for s in systems if s in RAG]
    if rag:
        from .baselines import RAGSystem
        from .embed import Embedder, Reranker
        from .retrieval import Index

        t0 = time.perf_counter()
        index = Index(all_passages(pages), Embedder(cfg["embedder"]))
        print(f"index: {len(index.passages)} passages in {time.perf_counter() - t0:.0f}s", file=sys.stderr)
        reranker = Reranker(cfg["reranker"]) if cfg.get("reranker") and cfg["reranker"] != "none" else None
        for s in rag:
            system = RAGSystem(s, index, pages, cfg["llm"], k=cfg["k"], reranker=reranker if s == "hybrid" else None, pool=cfg["pool"])
            await run_system(s, system, questions, out_dir / f"{s}.jsonl", cfg["concurrency"])
            ingest[s] = {"cost_usd": 0.0}

    graph_systems = [s for s in systems if s in GRAPH]
    if graph_systems:
        from selfgraph import SelfGraph

        from .graph.build import build, open_store
        from .graph.qa import GraphQA
        from .ontology import schema

        for oracle in (False, True):
            todo = [s for s in graph_systems if (s == "graph_oracle") == oracle]
            if not todo:
                continue
            ns = f"timeqa-{graph_tag}" + ("-oracle" if oracle else "")
            manifest = await build(
                pages, store=cfg["store"], namespace=ns, model=cfg["extract_llm"], oracle_split=args.split if oracle else None,
                out_dir=build_dir, rebuild=args.rebuild, concurrency=cfg["concurrency"],
            )
            print(f"graph {ns}: {json.dumps(manifest['counts'])}", file=sys.stderr)
            print(llm.spend_report("graph build"), file=sys.stderr)
            async with SelfGraph(store=open_store(cfg["store"], ns), namespace=ns, schema=schema()) as graph:
                for s in todo:
                    qa = GraphQA(
                        graph, pages, cfg["llm"],
                        parser="llm" if s == "graph_llm_parse" else cfg["parser"],
                        time_reasoning="llm" if s == "graph_llm_time" else "graph",
                        abstain=s != "graph_no_abstain",
                        check_abstain=s != "graph_strict",
                        disambiguate=s != "graph_rank_only",
                        k=cfg["k"],
                    )
                    await run_system(s, qa, questions, out_dir / f"{s}.jsonl", cfg["concurrency"])
                    ingest[s] = {"cost_usd": (manifest.get("extraction_usage") or {}).get("cost_usd", 0.0), "amortized_over": n_full}

    prev = out_dir / "ingest.json"
    merged = {**(json.loads(prev.read_text()) if prev.exists() else {}), **ingest}
    prev.write_text(json.dumps(merged, indent=2))
    print("\n" + write_report(out_dir, merged))


async def build_only(args: argparse.Namespace) -> None:
    """Extract and write the graph for a split without answering anything (the slow, paid step)."""
    from .graph.build import build

    cfg = load_config(args.config, {"store": args.store})
    _, pages = load_split(args.split)
    manifest = await build(
        pages, store=cfg["store"], namespace=f"timeqa-{args.split}", model=cfg["extract_llm"],
        out_dir=ROOT / "results" / args.split, concurrency=args.concurrency or cfg["concurrency"],
    )
    print(json.dumps(manifest["counts"]), file=sys.stderr)
    print(llm.spend_report("graph build"), file=sys.stderr)


async def ask(args: argparse.Namespace) -> None:
    from selfgraph import SelfGraph

    from .graph.build import open_store
    from .graph.qa import GraphQA
    from .ontology import schema

    cfg = load_config(args.config, {"llm": args.llm, "store": args.store, "parser": args.parser})
    _, pages = load_split(args.split)
    ns = f"timeqa-{args.split}" + ("-oracle" if args.oracle else "")
    async with SelfGraph(store=open_store(cfg["store"], ns), namespace=ns, schema=schema()) as graph:
        qa = GraphQA(graph, pages, cfg["llm"], parser=cfg["parser"])
        pred = await qa.answer(Question("ask", args.question, [""], "", ""))
        print(json.dumps({k: v for k, v in pred.as_dict().items() if k not in ("raw",)}, indent=2, default=str))


async def cotenure(args: argparse.Namespace) -> None:
    """Who else held a stint at an organization during a window: connected parties across documents."""
    from selfgraph import SelfGraph

    from .graph.build import open_store
    from .graph.cotenure import cotenure_rows
    from .ontology import schema
    from .timeparse import fmt, parse_window

    cfg = load_config(args.config, {"store": args.store})
    ns = f"timeqa-{args.split}" + ("-oracle" if args.oracle else "")
    async with SelfGraph(store=open_store(cfg["store"], ns), namespace=ns, schema=schema()) as graph:
        for row in await cotenure_rows(graph, args.entity, parse_window(args.when)):
            print(" | ".join([row["person"], row["relation"], row["organization"], fmt(row["start"]), fmt(row["end"])]))


def main(argv: list[str] | None = None) -> None:
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=os.environ.get("TENURE_LOG", "WARNING"))
    p = argparse.ArgumentParser(prog="hydrachron")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("eval", "ask"):
        sp = sub.add_parser(name)
        sp.add_argument("--split", default="test", choices=["test", "dev", "human_test", "test_easy", "dev_easy"])
        sp.add_argument("--config")
        sp.add_argument("--llm")
        sp.add_argument("--store", choices=["hydradb", "kuzu"])
        sp.add_argument("--parser", choices=["llm", "rules"])
    ev = sub.choices["eval"]
    ev.add_argument("--systems", default="vector,hybrid,vector_entity,gold_page,graph,graph_oracle")
    ev.add_argument("--limit", type=int)
    ev.add_argument("--ids-file", help="question ids to answer, one per line (see subsets/)")
    ev.add_argument("--corpus", choices=["split", "questions"], default="split")
    ev.add_argument("--rebuild", action="store_true")
    bd = sub.add_parser("build", help="build the extracted graph of a split (paid LLM calls, cached)")
    bd.add_argument("--split", default="test", choices=["test", "dev"])
    bd.add_argument("--config")
    bd.add_argument("--store", choices=["hydradb", "kuzu"])
    bd.add_argument("--concurrency", type=int)
    ss = sub.add_parser("subsample", help="write a seeded random sample of question ids to subsets/")
    ss.add_argument("--split", default="test")
    ss.add_argument("--n", type=int, required=True)
    ss.add_argument("--seed", type=int, default=0)
    ss.add_argument("--out")
    ct = sub.add_parser("cotenure")
    ct.add_argument("entity")
    ct.add_argument("when", help='e.g. "between Jan 1990 and Dec 1995"')
    ct.add_argument("--split", default="test")
    ct.add_argument("--config")
    ct.add_argument("--store", choices=["hydradb", "kuzu"])
    ct.add_argument("--oracle", action="store_true")
    ak = sub.choices["ask"]
    ak.add_argument("question")
    ak.add_argument("--oracle", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "subsample":
        ids = sample_ids(args.split, args.n, args.seed)
        out = Path(args.out or SUBSET_DIR / f"{args.split}{args.n}.txt")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"# {len(ids)} {args.split} question ids, random.Random({args.seed}).sample, drawn from ids only\n" + "\n".join(ids) + "\n")
        print(f"wrote {len(ids)} ids to {out}")
        return
    asyncio.run({"eval": evaluate, "ask": ask, "cotenure": cotenure, "build": build_only}[args.cmd](args))


if __name__ == "__main__":
    main()
