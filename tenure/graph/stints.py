"""Stints: one time-bounded fact, normalised to month intervals, and the rules that fill in missing ends."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from ..timeparse import Interval, TimePoint, fmt, is_ongoing, month_index, parse_point

EARLIEST = month_index(1000)  # stands in for "since an unstated time"; SelfGraph needs a concrete effective time


@dataclass
class Stint:
    subject_id: str
    relation: str
    obj: str
    obj_type: str = "Thing"
    aliases: list[str] = field(default_factory=list)
    start: int | None = None
    end: int | None = None  # exclusive; None = open
    start_text: str | None = None
    end_text: str | None = None
    end_basis: str = "unknown"  # stated | implied | ongoing | inferred | open
    quote: str = ""
    page_id: str = ""

    @property
    def interval(self) -> Interval:
        return Interval(self.start, self.end)

    @property
    def rid(self) -> str:
        key = f"{self.subject_id}|{self.relation}|{self.obj.lower()}|{self.start}"
        return "relation:" + hashlib.sha1(key.encode()).hexdigest()[:20]

    def describe(self) -> str:
        return f"{self.relation} {self.obj} [{fmt(self.start)} → {fmt(self.end)})"


def _end_of(start: int, end_point: TimePoint) -> int:
    """A stated end as an exclusive bound. A year-only end means January 1 of that year (TimeQA's convention: its
    question generator never asks about a month of the end year); a month or a day includes that whole month ("until
    May 1995" holds in May 1995). An end that does not come after the start means the stint lasted within its
    start's own year or month."""
    end = end_point.t if end_point.span == 12 else end_point.t + 1
    return end if end > start else start + (12 if end_point.span == 12 else 1)


def normalise(
    subject_id: str,
    page_id: str,
    relation: str,
    obj: str,
    *,
    start: str | None,
    end: str | None,
    end_basis: str | None = None,
    obj_type: str = "Thing",
    aliases: list[str] | None = None,
    quote: str = "",
) -> Stint | None:
    """Turn raw strings into a Stint. Returns None for a fact with no usable time at all."""
    obj = re.sub(r"\s+", " ", (obj or "")).strip()
    if not obj:
        return None
    s, e = parse_point(start), parse_point(end)
    basis = (end_basis or "").lower()
    if s is None and e is None:
        return None
    st = Stint(subject_id, relation, obj, obj_type or "Thing", list(aliases or []), start_text=start, end_text=end, quote=quote or "", page_id=page_id)
    st.start = s.t if s is not None else EARLIEST
    if is_ongoing(end) or basis == "ongoing":
        st.end, st.end_basis = None, "ongoing"
    elif e is not None:
        st.end = _end_of(st.start, e)
        st.end_basis = basis if basis in ("stated", "implied") else "stated"
    elif s is not None and end is not None and str(end).strip() == str(start).strip():
        st.end, st.end_basis = s.next, "stated"
    else:
        st.end, st.end_basis = None, "unknown"
    return st


def infer_ends(stints: list[Stint]) -> list[Stint]:
    """Close stints with an unknown end at the next start of the same relation for the same subject (a club, a
    party, a spouse usually change in sequence); a stint with nothing after it stays open."""
    groups: dict[tuple[str, str], list[Stint]] = {}
    for s in stints:
        groups.setdefault((s.subject_id, s.relation), []).append(s)
    for group in groups.values():
        group.sort(key=lambda x: (x.start if x.start is not None else EARLIEST))
        for i, s in enumerate(group):
            if s.end_basis != "unknown":
                continue
            later = [o.start for o in group[i + 1 :] if o.start is not None and s.start is not None and o.start > s.start and o.obj.lower() != s.obj.lower()]
            if later:
                s.end, s.end_basis = min(later), "inferred"
            else:
                s.end_basis = "open"
    return stints


def merge_duplicates(stints: list[Stint]) -> list[Stint]:
    """Collapse exact duplicates (same subject, relation, object, start), keeping the better-bounded one."""
    rank = {"stated": 0, "implied": 1, "ongoing": 2, "inferred": 3, "unknown": 4, "open": 5}
    best: dict[str, Stint] = {}
    for s in stints:
        cur = best.get(s.rid)
        if cur is None or rank.get(s.end_basis, 9) < rank.get(cur.end_basis, 9):
            best[s.rid] = s
    return list(best.values())
