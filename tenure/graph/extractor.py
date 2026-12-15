"""A SelfGraph extractor that turns an article into a timeline of stints.

SelfGraph calls ``extract`` once per ``insert.text`` (its documented ``extractor=`` plug-in point), then stores the
source text as chunks, the entities, the relations with their effective times, and the evidence quotes with their
character offsets. One LLM call reads the whole article, so "the club" three sentences later still resolves; very long
articles are split at section headings with the subject named in every part.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from selfgraph.ids import entity_id
from selfgraph.models import Extraction

from .. import llm
from ..ontology import BY_NAME
from ..prompts import EXTRACT_SYSTEM, EXTRACT_USER
from .stints import EARLIEST, Stint, infer_ends, merge_duplicates, normalise

log = logging.getLogger("tenure.extract")
MAX_CHARS = 24_000
SUBJECT_TYPES = {"person", "organization", "team", "place", "position", "thing"}


def month_iso(t: int) -> str:
    y, m = divmod(t, 12)
    return f"{y:04d}-{m + 1:02d}-01"


def _parts(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    parts, cur = [], ""
    for block in re.split(r"(?=\n## )", text):
        if cur and len(cur) + len(block) > MAX_CHARS:
            parts.append(cur)
            cur = ""
        cur += block
        while len(cur) > MAX_CHARS:  # one enormous section
            parts.append(cur[:MAX_CHARS])
            cur = cur[MAX_CHARS:]
    if cur.strip():
        parts.append(cur)
    return parts


def locate(text: str, quote: str) -> tuple[int, int] | None:
    """Character offsets of a quote in the source, tolerating whitespace differences."""
    if not quote:
        return None
    i = text.find(quote)
    if i >= 0:
        return i, i + len(quote)
    pattern = r"\s+".join(re.escape(w) for w in quote.split())
    m = re.search(pattern, text)
    return (m.start(), m.end()) if m else None


class TemporalExtractor:
    """``extract(document)`` with ``document.metadata = {"subject": title, "page_id": id}``."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.usage = llm.Usage()
        self.stints: dict[str, list[Stint]] = {}
        self.failures: list[str] = []
        self._memo: dict[tuple[str, int], tuple[str, list[dict[str, Any]]]] = {}

    async def facts_for(self, subject: str, text: str) -> tuple[str, list[dict[str, Any]]]:
        key = (subject, hash(text))
        if key not in self._memo:
            self._memo[key] = await self._facts_for(subject, text)
        return self._memo[key]

    async def _facts_for(self, subject: str, text: str) -> tuple[str, list[dict[str, Any]]]:
        subject_type, facts = "Person", []
        for part in _parts(text):
            reply = await llm.complete(
                self.model, EXTRACT_SYSTEM, EXTRACT_USER.format(subject=subject, text=part), json_mode=True, max_tokens=8000
            )
            self.usage.add(reply.usage)
            try:
                data = reply.json()
            except Exception:
                self.failures.append(subject)
                continue
            st = str(data.get("subject_type") or "Person").strip()
            subject_type = st if st.lower() in SUBJECT_TYPES else subject_type
            facts.extend(f for f in data.get("facts") or [] if isinstance(f, dict))
        return subject_type.capitalize(), facts

    async def extract(self, document: Any) -> Extraction:
        meta = document.metadata or {}
        subject, page_id = meta["subject"], meta["page_id"]
        subject_type, facts = await self.facts_for(subject, document.text)
        sid = entity_id(subject_type, subject)
        stints: list[Stint] = []
        for f in facts:
            rel = str(f.get("relation") or "").strip().upper().replace(" ", "_")
            if rel not in BY_NAME:
                continue
            s = normalise(
                sid,
                page_id,
                rel,
                str(f.get("object") or ""),
                start=f.get("start"),
                end=f.get("end"),
                end_basis=f.get("end_basis"),
                obj_type=BY_NAME[rel].obj,
                aliases=[str(a) for a in (f.get("aliases") or []) if a],
                quote=str(f.get("quote") or ""),
            )
            if s is not None:
                stints.append(s)
        stints = infer_ends(merge_duplicates(stints))
        self.stints[page_id] = stints
        return to_extraction(sid, subject_type, subject, page_id, stints, document.text)


def to_extraction(sid: str, subject_type: str, subject: str, page_id: str, stints: list[Stint], text: str) -> Extraction:
    """SelfGraph facts for one page: the subject, each object, and one relation per stint with its evidence."""
    entities: dict[str, dict] = {
        sid: {"id": sid, "type": subject_type, "name": subject, "external_ids": {"wikipedia": page_id}, "properties": {"page_id": page_id}}
    }
    relations = []
    for s in stints:
        oid = entity_id(s.obj_type, s.obj)
        ent = entities.setdefault(oid, {"id": oid, "type": s.obj_type, "name": s.obj, "aliases": []})
        ent["aliases"] = sorted({*ent.get("aliases", []), *(a for a in s.aliases if a and a != s.obj)})
        span = locate(text, s.quote)
        evidence = {"source_id": page_id, "quote": s.quote[:1000] or None}
        if span:
            evidence.update(start_offset=span[0], end_offset=span[1])
        relations.append(
            {
                "id": s.rid,
                "from_entity": sid,
                "type": s.relation,
                "to_entity": oid,
                "event_time": month_iso(s.start if s.start is not None else EARLIEST),
                "properties": {
                    "start": s.start,
                    "end": s.end,
                    "start_text": s.start_text,
                    "end_text": s.end_text,
                    "end_basis": s.end_basis,
                    "object_name": s.obj,
                    "page_id": page_id,
                },
                "evidence": [evidence] if s.quote else [],
            }
        )
    return Extraction.model_validate({"entities": list(entities.values()), "relations": relations})
