import asyncio

import pytest

from tenure.graph.stints import infer_ends, normalise
from tenure.prompts import final_answer
from tenure.scoring import mcnemar, score_one
from tenure.timeparse import Interval, month_index, parse_point, parse_window


def m(y, mo=1):
    return month_index(y, mo)


@pytest.mark.parametrize(
    "q,start,end,kind",
    [
        ("Which team did A play for between Apr 1987 and Nov 1988?", m(1987, 4), m(1988, 12), "between"),
        ("Which position did B hold in Feb 2011?", m(2011, 2), m(2011, 3), "in"),
        ("Who was the spouse of C in 1990?", m(1990), m(1991), "in"),
        ("Who was the spouse of G in late 1970s?", m(1977), m(1980), "decade"),
        ("Which team did O belong to in early 2000s?", m(2000), m(2003), "decade"),
        ("What position did X hold before Apr 2004?", None, m(2004, 5), "before"),
        ("What was the parent of Y after Aug 2018?", m(2018, 8), None, "after"),
        ("Which school did M go to from 1985 to 1989?", m(1985), m(1989), "from_to"),
    ],
)
def test_windows(q, start, end, kind):
    w = parse_window(q)
    assert w is not None and w.kind == kind
    assert (w.interval.start, w.interval.end) == (start, end)


def test_points():
    assert parse_point("1985") .t == m(1985) and parse_point("1985").span == 12
    assert parse_point("May 1995").t == m(1995, 5)
    assert parse_point("6 May 2021").t == m(2021, 5)
    assert parse_point("2021-05-06").t == m(2021, 5)
    assert parse_point("present") is None and parse_point(None) is None


def test_stint_bounds_follow_timeqa_convention():
    # year-only end: exclusive at January 1 of that year
    s = normalise("p:a", "/wiki/A", "MEMBER_OF_TEAM", "Port F.C", start="1985", end="1989")
    assert (s.start, s.end) == (m(1985), m(1989))
    # month end: that month is included
    s = normalise("p:a", "/wiki/A", "PARENT_ORGANIZATION", "GMM", start="Aug 2017", end="Aug 2018")
    assert s.end == m(2018, 9)
    # a single year
    s = normalise("p:a", "/wiki/A", "AWARD", "X", start="1990", end="1990")
    assert (s.start, s.end) == (m(1990), m(1991))
    # ongoing
    s = normalise("p:a", "/wiki/A", "HELD_POSITION", "MP", start="2005", end="present")
    assert s.end is None and s.end_basis == "ongoing"
    assert normalise("p:a", "/wiki/A", "SPOUSE", "B", start=None, end=None) is None


def test_infer_ends():
    a = normalise("p:a", "", "SPOUSE", "B", start="1970", end=None)
    b = normalise("p:a", "", "SPOUSE", "C", start="1980", end=None)
    infer_ends([a, b])
    assert a.end == m(1980) and a.end_basis == "inferred"
    assert b.end is None and b.end_basis == "open"


def test_overlap():
    port = Interval(m(1985), m(1989))
    assert port.overlaps(Interval(m(1987, 4), m(1988, 12)))
    assert not port.overlaps(Interval(m(1989), m(1990)))
    assert port.overlaps(Interval(None, m(1986)))
    assert Interval(m(2017, 8), None).overlaps(Interval(m(2018, 8), None))
    assert port.overlap_months(Interval(m(1987, 4), m(1988, 12))) == 20


def test_official_metric():
    assert score_one("Port F.C.", ["Port F.C", "Thailand national football team"]) == (1, 1.0)
    assert score_one("", [""]) == (1, 1)
    assert score_one("Pahang", [""]) == (0, 0)
    assert score_one("", ["Pahang FA"]) == (0, 0)


def test_final_answer():
    assert final_answer("He moved in 1989.\nAnswer: Pahang FA.") == "Pahang FA"
    assert final_answer("Nothing about 1999.\nAnswer: unanswerable") == ""
    assert final_answer("**Answer:** Port F.C") == "Port F.C"


def test_mcnemar():
    r = mcnemar([1] * 50 + [0] * 50, [1] * 50 + [1] * 30 + [0] * 20)
    assert r["b_only"] == 30 and r["a_only"] == 0 and r["p_value"] < 1e-6
