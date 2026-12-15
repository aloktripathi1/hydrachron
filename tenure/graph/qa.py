"""Answer a time-sensitive question from the graph, with the path and the source behind the answer.

1. Parse: subject and candidate relation types (LLM, or the question templates for the ``rules`` parser); the time
   window is parsed deterministically (``timeparse.parse_window``).
2. Resolve the subject to an entity with SelfGraph's identity lookup (name, alias, then fuzzy).
3. Ask SelfGraph which stints of that relation were valid at any point in the window
   (``relations.list(from_entity, type, valid_from, valid_to)``). The interval test happens in the graph read.
4. Pick the stint that covers the most of the window. If the subject has stints of that relation but none in the
   window, abstain: the graph knows the timeline and nothing held then.
5. Fall back to reading the subject's own page (graph-routed RAG) only when the graph holds no stint of any candidate
   relation for the subject, or the question carries no time.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from ..base import Prediction
from ..data import RELATIONS_JSON, Page, Question
from ..llm import Usage, complete
from ..ontology import BY_NAME, BY_PID, NAMES
from ..prompts import ANSWER_SYSTEM, ANSWER_USER, PARSE_SYSTEM, PARSE_USER, final_answer
from ..retrieval import tokens
from ..timeparse import Interval, Window, fmt, parse_window
from .extractor import month_iso

_RANK = {"stated": 0, "implied": 1, "ongoing": 1, "inferred": 2, "open": 3, "unknown": 3}


@dataclass
class Parsed:
    subject: str
    relations: list[str]
    window: Window | None
    usage: Usage = field(default_factory=Usage)


# Phrasings seen in the dev split that relations.json does not list.
EXTRA_TEMPLATES = {"P463": ["What organization or association or team did $1 join $4?"]}


class RulesParser:
    """Matches TimeQA's published question templates (``relations.json``). Free and deterministic, but it only knows
    the template phrasings; the LLM parser handles paraphrases.

    The time phrase is cut out first (``parse_window`` already finds it), so the subject is whatever the template
    leaves, however many words it has. Templates of different relations overlap ("the chair of" and "the head of"),
    so every matching relation is returned, most specific template first, and the caller tries them in order."""

    def __init__(self, path: Path | None = None) -> None:
        path = path or RELATIONS_JSON
        rels = json.load(open(path, encoding="utf-8"))
        self.patterns: list[tuple[re.Pattern[str], str, int]] = []
        for pid, spec in rels.items():
            rel = BY_PID.get(pid)
            if rel is None:
                continue
            for tpl in [*(spec.get("template") or []), *EXTRA_TEMPLATES.get(pid, [])]:
                body = re.sub(r"\s+", " ", re.sub(r"\s*\$[2-9]", "", tpl.strip().rstrip("?").strip()))
                literal = len(re.sub(r"\$1", "", body))
                rx = re.escape(body).replace(r"\$1", r"(?P<subj>.+)")
                self.patterns.append((re.compile(r"^" + rx + r"\s*\??$", re.I), rel.name, literal))
        self.patterns.sort(key=lambda p: -p[2])

    @staticmethod
    def strip_time(question: str) -> str:
        w = parse_window(question)
        text = question.replace(w.text, " ", 1) if w else question
        return re.sub(r"\s+", " ", text).strip()

    def parse(self, question: str) -> tuple[str, list[str]] | None:
        stripped = self.strip_time(question)
        subject: str | None = None
        rels: list[str] = []
        for rx, rel, _ in self.patterns:
            m = rx.match(stripped)
            if not m:
                continue
            if subject is None:
                subject = m.group("subj").strip()
            if rel not in rels:
                rels.append(rel)
        return (subject, rels) if subject else None


class GraphQA:
    def __init__(
        self,
        graph: Any,
        pages: dict[str, Page],
        model: str,
        *,
        parser: str = "llm",
        time_reasoning: str = "graph",  # graph | llm (ablation: the LLM reads the timeline and does the dates)
        abstain: bool = True,
        k: int = 8,
        fallback: bool = True,  # False: never call the LLM; a question the graph cannot answer is reported as such
        rules_path: Path | None = None,
    ) -> None:
        self.graph, self.pages, self.model = graph, pages, model
        self.parser, self.time_reasoning, self.abstain, self.k, self.fallback = parser, time_reasoning, abstain, k, fallback
        self.rules = RulesParser(rules_path)
        self._page_bm25: dict[str, BM25Okapi] = {}
        self._all = [p for page in pages.values() for p in page.passages]
        self._corpus_bm25: BM25Okapi | None = None
        self._gate = asyncio.Semaphore(8)

    @property
    def _all_bm25(self) -> BM25Okapi:
        if self._corpus_bm25 is None:
            self._corpus_bm25 = BM25Okapi([tokens(p.render()) for p in self._all])
        return self._corpus_bm25

    # ---- parsing -------------------------------------------------------------------------------------------

    async def parse(self, question: str) -> Parsed:
        window = parse_window(question)
        if self.parser == "rules":
            hit = self.rules.parse(question)
            if hit:
                return Parsed(hit[0], hit[1], window)
            if not self.fallback:  # offline mode: an unrecognised phrasing is reported, never sent to an LLM
                return Parsed("", [], window)
        reply = await complete(self.model, PARSE_SYSTEM, PARSE_USER.format(question=question), json_mode=True, max_tokens=300)
        try:
            data = reply.json()
        except Exception:
            data = {}
        rels = [str(r).strip().upper() for r in (data.get("relations") or []) if str(r).strip().upper() in BY_NAME]
        subject = str(data.get("subject") or "").strip()
        if not subject:
            hit = self.rules.parse(question)
            subject, rels = (hit[0], rels or hit[1]) if hit else (question, rels)
        return Parsed(subject, rels[:3] or NAMES[:3], window, reply.usage)

    # ---- graph reads ---------------------------------------------------------------------------------------

    async def resolve(self, name: str) -> list[Any]:
        matches = await self.graph.entities.find(name, limit=5)
        if not matches:
            matches = await self.graph.entities.find(name, fuzzy=True, limit=5)
        return matches

    async def stints(self, sid: str, rel: str, window: Interval | None = None) -> list[Any]:
        kwargs: dict[str, Any] = {"from_entity": sid, "type": rel, "limit": 500}
        if window is None:
            kwargs["include_invalidated"] = True
        else:
            if window.start is not None:
                kwargs["valid_from"] = month_iso(window.start)
            if window.end is not None:
                kwargs["valid_to"] = month_iso(window.end)
            if window.start is None and window.end is None:
                kwargs["include_invalidated"] = True
        page = await self.graph.relations.list(**kwargs)
        items = list(getattr(page, "items", page))
        if window is None or (window.start is None and window.end is None):  # every version, newest per id
            newest: dict[str, Any] = {}
            for r in items:
                if r.id not in newest or r.revision > newest[r.id].revision:
                    newest[r.id] = r
            items = list(newest.values())
        return items

    @staticmethod
    def interval_of(rel: Any) -> Interval:
        p = rel.properties
        return Interval(p.get("start"), p.get("end"))

    async def evidence(self, rel: Any) -> list[dict[str, Any]]:
        page = await self.graph.relations.evidence(rel.id)
        out = []
        for e in list(getattr(page, "items", page))[:2]:
            out.append({"source_id": e.source_id, "quote": e.quote, "start_offset": e.start_offset, "end_offset": e.end_offset})
        return out

    # ---- answering -----------------------------------------------------------------------------------------

    async def answer(self, q: Question) -> Prediction:
        async with self._gate:
            return await self._answer(q)

    async def _answer(self, q: Question) -> Prediction:
        t0 = time.perf_counter()
        usage = Usage()
        parsed = await self.parse(q.question)
        usage.add(parsed.usage)
        matches = await self.resolve(parsed.subject)
        on_record: list[tuple[str, str, list[Any]]] = []  # (subject, relation, every stint) for relations with stints
        for match in matches[:2]:
            sid = match.entity.id if hasattr(match, "entity") else match.id
            for rel in parsed.relations:  # best-guess relation first; the first one with a stint in the window wins
                every = await self.stints(sid, rel)
                if not every:
                    continue
                on_record.append((sid, rel, every))
                if parsed.window is None or self.time_reasoning == "llm":
                    return await self._read_timeline(q, parsed, sid, rel, every, usage, t0)
                hits = await self.stints(sid, rel, parsed.window.interval)
                if hits:
                    return await self._pick(q, parsed, sid, rel, hits, every, usage, t0)
            if on_record:
                break
        if on_record and self.abstain:
            sid, rel, every = on_record[0]
            lines = "; ".join(
                f"{r.properties.get('object_name')} [{fmt(r.properties.get('start'))} → {fmt(r.properties.get('end'))})"
                for r in sorted(every, key=lambda r: r.properties.get("start") or 0)
            )
            return Prediction(
                q.qid,
                "",
                usage=usage,
                latency_s=time.perf_counter() - t0 + usage.latency_s,
                route="abstain",
                path=[{"subject": sid, "relation": rel, "window": str(parsed.window.interval)}],
                explanation=f"{len(every)} {rel} stints on record for {sid} ({lines}); none overlaps {parsed.window.interval}.",
            )
        return await self._fallback(q, parsed, matches, usage, t0, "no stint of " + "/".join(parsed.relations) if matches else "subject not in graph")

    async def _pick(self, q, parsed, sid, rel, hits, every, usage, t0) -> Prediction:
        w = parsed.window.interval

        def score(r: Any) -> tuple:
            iv = self.interval_of(r)
            # most overlap first; on a boundary month, the stint already running beats the one starting then
            started_before = iv.start is None or w.start is None or iv.start < w.start
            return (iv.overlap_months(w), started_before, -_RANK.get(r.properties.get("end_basis", "open"), 3), iv.contains(w))

        best = max(hits, key=score)
        ev = await self.evidence(best)
        iv = self.interval_of(best)
        name = best.properties.get("object_name") or best.to_entity
        return Prediction(
            q.qid,
            name,
            usage=usage,
            latency_s=time.perf_counter() - t0 + usage.latency_s,
            route="graph",
            path=[
                {
                    "subject": sid,
                    "relation": rel,
                    "object": best.to_entity,
                    "object_name": name,
                    "valid": str(iv),
                    "end_basis": best.properties.get("end_basis"),
                    "relation_id": best.id,
                    "window": str(w),
                    "overlap_months": iv.overlap_months(w),
                    "also_valid": [h.properties.get("object_name") for h in hits if h.id != best.id],
                }
            ],
            evidence=ev,
            explanation=f"{name} held {iv}, which overlaps {w} by {iv.overlap_months(w)} months.",
        )

    async def _read_timeline(self, q, parsed, sid, rel, every, usage, t0) -> Prediction:
        """The LLM reads the subject's timeline from the graph and does the date reasoning itself (no-time questions,
        and the ``time_reasoning=llm`` ablation)."""
        rows = sorted(every, key=lambda r: r.properties.get("start") or 0)
        ctx = "\n".join(
            f"- {sid} {rel} {r.properties.get('object_name')}: from {fmt(r.properties.get('start'))} "
            f"to {fmt(r.properties.get('end')) if r.properties.get('end') is not None else 'unknown/ongoing'}"
            for r in rows
        )
        reply = await complete(self.model, ANSWER_SYSTEM, ANSWER_USER.format(context=ctx, question=q.question))
        usage.add(reply.usage)
        return Prediction(
            q.qid, final_answer(reply.text), usage=usage, latency_s=time.perf_counter() - t0 + usage.latency_s,
            route="timeline_llm", path=[{"subject": sid, "relation": rel, "timeline": ctx}], raw=reply.text,
        )

    async def _fallback(self, q, parsed, matches, usage, t0, why: str) -> Prediction:
        """Graph-routed RAG: read the resolved subject's own page; with no subject, BM25 over the corpus."""
        if not self.fallback:
            return Prediction(
                q.qid, "", usage=usage, latency_s=time.perf_counter() - t0, route="no_match", explanation=why
            )
        page_id = None
        for m in matches[:1]:
            ent = m.entity if hasattr(m, "entity") else m
            page_id = (ent.properties or {}).get("page_id") or (ent.external_ids or {}).get("wikipedia")
        if page_id and page_id in self.pages:
            passages = self.pages[page_id].passages
            bm = self._page_bm25.get(page_id)
            if bm is None:
                bm = self._page_bm25[page_id] = BM25Okapi([tokens(p.render()) for p in passages])
            order = np.argsort(-bm.get_scores(tokens(q.question)))[: self.k]
            chosen = [passages[i] for i in sorted(order)]
        else:
            order = np.argsort(-self._all_bm25.get_scores(tokens(q.question)))[: self.k]
            chosen = [self._all[i] for i in order]
        ctx = "\n\n".join(p.render() for p in chosen)
        reply = await complete(self.model, ANSWER_SYSTEM, ANSWER_USER.format(context=ctx, question=q.question))
        usage.add(reply.usage)
        return Prediction(
            q.qid, final_answer(reply.text), usage=usage, latency_s=time.perf_counter() - t0 + usage.latency_s,
            route="fallback", context_ids=[p.pid for p in chosen], explanation=why, raw=reply.text,
        )
