"""HydraChron demo: ask who held what, when. Answers come from the embedded graph; no LLM is called.

    uvicorn app.main:app            # restores app/data/snapshot.json.gz into embedded Kuzu on first start
"""

from __future__ import annotations

import gzip
import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from selfgraph import KuzuStore, SelfGraph

from tenure.base import Prediction
from tenure.data import Question
from tenure.graph.cotenure import cotenure_rows
from tenure.graph.qa import GraphQA
from tenure.ontology import BY_NAME, schema
from tenure.timeparse import fmt, parse_window

from . import snapshot

HERE = Path(__file__).resolve().parent
log = logging.getLogger("hydrachron.app")
STATE: dict[str, Any] = {}

# KYC mode: the role asked about, as the question template the graph's parser understands.
ROLES = {
    "chair": "Who was the chair of {who} {when}?",
    "ceo": "Who was the chief executive officer of {who} {when}?",
    "director": "Who was the director or manager of {who} {when}?",
    "owner": "Who was the owner of {who} {when}?",
    "president": "Who was the president of {who} {when}?",
    "position": "Which position did {who} hold {when}?",
    "employer": "Which employer did {who} work for {when}?",
    "party": "Which political party did {who} belong to {when}?",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = await snapshot.restore()
    async with SelfGraph(store=KuzuStore(str(path)), namespace=snapshot.NAMESPACE, schema=schema()) as graph:
        STATE["graph"] = graph
        STATE["qa"] = GraphQA(graph, {}, "none", parser="rules", fallback=False, rules_path=snapshot.DATA / "relations.json")
        STATE["pages"] = json.load(gzip.open(snapshot.PAGES, "rt", encoding="utf-8"))
        STATE["meta"] = json.loads(snapshot.META.read_text())
        yield


app = FastAPI(title="HydraChron", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse({"detail": "Something went wrong reading the graph. Try another question."}, status_code=500)


class Ask(BaseModel):
    question: str = Field(max_length=300)


def sentence(text: str, obj: str, start_text: str | None, end_text: str | None, quote: str | None) -> str:
    """The sentence of the source page that states the stint. An extracted graph carries the model's verbatim quote;
    the gold graph only knows the object name, so there the sentence naming the object and a date of the stint is
    searched for, and nothing is shown when no sentence has both."""
    if quote and len(quote) >= max(30, len(obj) + 15):
        return quote
    years = [m.group(0) for t in (start_text, end_text) for m in [re.search(r"\d{4}", str(t or ""))] if m]
    best, best_score = "", 1
    for s in re.split(r"(?<=[.!?])\s+|\n+", text):
        if obj and obj.lower() in s.lower() and len(s) < 700:
            score = 1 + sum(y in s for y in years)
            if score > best_score:
                best, best_score = s.strip(), score
    return best


def stint_row(r: Any, chosen: str | None = None) -> dict[str, Any]:
    p = r.properties
    return {
        "id": r.id,
        "object": p.get("object_name") or r.to_entity,
        "start": p.get("start"),
        "end": p.get("end"),
        "start_text": fmt(p.get("start")),
        "end_text": fmt(p.get("end")) if p.get("end") is not None else "present",
        "end_basis": p.get("end_basis"),
        "matched": r.id == chosen,
    }


async def answer(question: str) -> dict[str, Any]:
    qa: GraphQA = STATE["qa"]
    parsed = await qa.parse(question)
    window = parsed.window
    out: dict[str, Any] = {"question": question, "window": None, "meta": STATE["meta"]}
    if window:
        out["window"] = {"text": window.text, "start": window.interval.start, "end": window.interval.end, "kind": window.kind,
                         "start_text": fmt(window.interval.start), "end_text": fmt(window.interval.end)}
    if not parsed.relations or not parsed.subject:
        out.update(route="unparsed", answer=None, explanation=(
            "Ask in the form 'Which team did X play for in 1987?', 'Who was the chair of Y between 1990 and 1995?' "
            "or 'Which position did X hold in Feb 2011?'. This demo runs without an LLM, so it reads those phrasings."))
        return out
    pred: Prediction = await qa.answer(Question("ask", question, [""], "", ""))
    out.update(route=pred.route, answer=pred.answer or None, explanation=pred.explanation, subject_query=parsed.subject)
    if pred.route not in ("graph", "abstain") or not pred.path:
        out["explanation"] = f"'{parsed.subject}' is not in the graph for {', '.join(parsed.relations)}."
        out["route"] = "not_found"
        return out
    step = pred.path[0]
    sid, rel = step["subject"], step["relation"]
    ent = await qa.graph.entities.get(sid)
    chosen = step.get("relation_id")
    rows = sorted(await qa.stints(sid, rel), key=lambda r: r.properties.get("start") or 0)
    out["subject"] = {"id": sid, "name": getattr(ent, "name", sid)}
    out["relation"] = {"type": rel, "description": BY_NAME[rel].description}
    out["path"] = {"subject": out["subject"]["name"], "relation": rel, "window": out["window"], "object": pred.answer or None,
                   "valid": step.get("valid"), "also_valid": step.get("also_valid") or []}
    out["timeline"] = [stint_row(r, chosen) for r in rows]
    if chosen:
        r = next(x for x in rows if x.id == chosen)
        ev = (pred.evidence or [{}])[0]
        page = STATE["pages"].get(ev.get("source_id") or r.properties.get("page_id"), {})
        p = r.properties
        out["quote"] = {
            "text": sentence(page.get("text", ""), p.get("object_name") or "", p.get("start_text"), p.get("end_text"), ev.get("quote")),
            "source": ev.get("source_id"),
            "title": page.get("title"),
        }
    return out


@app.post("/api/ask")
async def ask(body: Ask) -> JSONResponse:
    q = body.question.strip()
    if not q:
        raise HTTPException(400, "empty question")
    return JSONResponse(await answer(q))


@app.get("/api/kyc")
async def kyc(who: str = Query(max_length=200), role: str = Query(max_length=20), when: str = Query(max_length=80)) -> JSONResponse:
    if role not in ROLES:
        raise HTTPException(400, f"role must be one of {sorted(ROLES)}")
    return JSONResponse(await answer(ROLES[role].format(who=who.strip(), when=when.strip())))


@app.get("/api/cotenure")
async def cotenure(org: str = Query(max_length=200), when: str = Query("", max_length=80)) -> JSONResponse:
    window = parse_window(f"Who was there {when}?") if when.strip() else None
    rows = await cotenure_rows(STATE["graph"], org, window)
    for r in rows:
        r["start_text"], r["end_text"] = fmt(r["start"]), (fmt(r["end"]) if r["end"] is not None else "present")
    return JSONResponse({"organization": org, "window": window.text if window else None, "rows": rows[:200], "count": len(rows),
                         "meta": STATE["meta"]})


@app.get("/api/meta")
async def meta() -> JSONResponse:
    ex = HERE / "data" / "examples.json"
    return JSONResponse({**STATE["meta"], "examples": json.loads(ex.read_text()) if ex.exists() else {}, "roles": list(ROLES)})


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(HERE / "index.html")
