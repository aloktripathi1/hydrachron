"""Time arithmetic at month resolution, and parsers for question windows and fact bounds.

Time is an integer month index, ``year * 12 + (month - 1)``. An interval is half-open, ``[start, end)``, and a missing
bound is unbounded. A bound given only as a year means January 1 of that year. That is also the convention TimeQA's
question generator uses (``Process.ipynb``: a year-only ``Time`` has month 0, which sorts before every month of that
year), so a stint stated as "1985 to 1989" covers January 1985 up to, not including, January 1989.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

MONTHS = {
    m: i + 1
    for i, names in enumerate(
        [
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ]
    )
    for m in names
}
_MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ONGOING = {"present", "now", "current", "currently", "ongoing", "today", "incumbent", "to date"}


def month_index(year: int, month: int = 1) -> int:
    return year * 12 + (month - 1)


def fmt(t: int | None) -> str:
    if t is None:
        return "open"
    y, m = divmod(t, 12)
    return f"{_MONTH_NAMES[m]} {y}"


@dataclass(frozen=True)
class Interval:
    """Half-open month interval ``[start, end)``; None means unbounded on that side."""

    start: int | None
    end: int | None

    def overlaps(self, other: Interval) -> bool:
        lo_ok = self.start is None or other.end is None or self.start < other.end
        hi_ok = other.start is None or self.end is None or other.start < self.end
        return lo_ok and hi_ok

    def overlap_months(self, other: Interval, horizon: tuple[int, int] = (month_index(1000), month_index(2031))) -> int:
        lo = max(self.start if self.start is not None else horizon[0], other.start if other.start is not None else horizon[0])
        hi = min(self.end if self.end is not None else horizon[1], other.end if other.end is not None else horizon[1])
        return max(0, hi - lo)

    def contains(self, other: Interval) -> bool:
        lo = self.start is None or (other.start is not None and self.start <= other.start)
        hi = self.end is None or (other.end is not None and other.end <= self.end)
        return lo and hi

    def __str__(self) -> str:
        return f"[{fmt(self.start)} → {fmt(self.end)})"


@dataclass(frozen=True)
class TimePoint:
    """A parsed time with its precision: the month index of its start and its length in months."""

    t: int
    span: int  # 12 for a year, 1 for a month or a day

    @property
    def next(self) -> int:
        return self.t + self.span


_YEAR = r"(\d{3,4})"
_MON = r"([A-Za-z]{3,9})\.?"
_PATTERNS = [
    (re.compile(rf"^(\d{{1,2}})\s+{_MON}\s*,?\s+{_YEAR}$"), lambda m: (int(m[3]), MONTHS.get(m[2].lower()), 1)),  # 6 May 2021
    (re.compile(rf"^{_MON}\s+(\d{{1,2}}),?\s+{_YEAR}$"), lambda m: (int(m[3]), MONTHS.get(m[1].lower()), 1)),  # May 6, 2021
    (re.compile(rf"^{_MON}\s*,?\s+{_YEAR}$"), lambda m: (int(m[2]), MONTHS.get(m[1].lower()), 1)),  # May 2021
    (re.compile(rf"^{_YEAR}-(\d{{1,2}})(?:-(\d{{1,2}}))?$"), lambda m: (int(m[1]), int(m[2]), 1)),  # 2021-05(-06)
    (re.compile(rf"^(?:c\.\s*|circa\s+|around\s+)?{_YEAR}s?$"), lambda m: (int(m[1]), None, 12)),  # 1985
]


def parse_point(text: str | None) -> TimePoint | None:
    """Parse a single date-like string to a TimePoint, or None when it is empty, ongoing, or unparseable."""
    if text is None:
        return None
    s = str(text).strip().strip(".").strip()
    if not s or s.lower() in ONGOING:
        return None
    for pattern, build in _PATTERNS:
        m = pattern.match(s)
        if m:
            year, month, span = build(m)
            if month is None and span == 1:
                return None
            if month is not None and not 1 <= month <= 12:
                return None
            if not 1 <= year <= 2100:
                return None
            return TimePoint(month_index(year, month or 1), 12 if month is None else 1)
    return None


def is_ongoing(text: str | None) -> bool:
    return text is not None and str(text).strip().strip(".").lower() in ONGOING


# ---------------------------------------------------------------------------------------------------------------
# Question windows
# ---------------------------------------------------------------------------------------------------------------

_T = r"((?:\d{1,2}\s+)?(?:[A-Z][a-z]{2,8}\.?\s+)?(?:\d{1,2},?\s+)?\d{3,4})"
_Q_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("between", re.compile(rf"\bbetween\s+{_T}\s+and\s+{_T}")),
    ("from_to", re.compile(rf"\bfrom\s+{_T}\s+(?:to|until|till)\s+{_T}")),
    ("decade", re.compile(r"\bin\s+(?:the\s+)?(early|mid|middle|late)?[\s-]*(\d{3})0s\b")),
    ("before", re.compile(rf"\b(?:before|prior to|until|till)\s+{_T}")),
    ("after", re.compile(rf"\b(?:after|since|from)\s+{_T}")),
    ("in", re.compile(rf"\b(?:in|on|during|as of|at|around)\s+{_T}")),
]


@dataclass(frozen=True)
class Window:
    kind: str
    interval: Interval
    text: str


def parse_window(question: str) -> Window | None:
    """Find the time constraint in a question and turn it into a half-open month window.

    ``between A and B`` includes B's whole month (or year). ``before X`` and ``after X`` are open on one side.
    ``in early/mid/late 1990s`` maps to 1990-93, 1993-97 and 1997-2000. Returns None when the question has no time.
    """
    for kind, pattern in _Q_PATTERNS:
        m = pattern.search(question)
        if not m:
            continue
        if kind == "decade":
            part, dec = (m[1] or "").lower(), int(m[2]) * 10
            lo, hi = {"early": (0, 3), "mid": (3, 7), "middle": (3, 7), "late": (7, 10)}.get(part, (0, 10))
            return Window(kind, Interval(month_index(dec + lo), month_index(dec + hi)), m[0])
        if kind in ("between", "from_to"):
            a, b = parse_point(m[1]), parse_point(m[2])
            if a is None or b is None:
                continue
            end = b.next if kind == "between" else max(b.t, a.next)
            return Window(kind, Interval(a.t, max(end, a.next)), m[0])
        p = parse_point(m[1])
        if p is None:
            continue
        if kind == "before":
            return Window(kind, Interval(None, p.next), m[0])
        if kind == "after":
            return Window(kind, Interval(p.t, None), m[0])
        return Window(kind, Interval(p.t, p.next), m[0])
    return None


def today_index() -> int:
    d = date.today()
    return month_index(d.year, d.month)
