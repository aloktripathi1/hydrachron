"""End to end on an embedded store: a page goes in through SelfGraph's extractor hook, stints are ended at their stated
times, and the question is answered by SelfGraph's own range read."""

import os
import tempfile

from selfgraph import KuzuStore, SelfGraph

from tenure.data import Page, Passage, Question
from tenure.graph.build import OracleExtractor
from tenure.data import GoldStint
from tenure.graph.ends import end_relations
from tenure.graph.extractor import month_iso
from tenure.graph.qa import GraphQA
from tenure.ontology import schema

PAGE = Page("/wiki/Attaphol_Buspakom", "Attaphol Buspakom", [
    Passage("/wiki/Attaphol_Buspakom#p0", "/wiki/Attaphol_Buspakom", "Attaphol Buspakom", "Club career",
            "Attaphol began his career at Thai Port FC in 1985. He played for the club until 1989, then moved to "
            "Malaysia for two seasons for Pahang FA, then returned to Port from 1991 to 1994."),
])
GOLD = [
    GoldStint(PAGE.page_id, "P54", "Port F.C", "1985", "1989"),
    GoldStint(PAGE.page_id, "P54", "Pahang FA", "1989", "1991"),
    GoldStint(PAGE.page_id, "P54", "Port F.C", "1991", "1994"),
    GoldStint(PAGE.page_id, "P54", "Thailand national football team", "1985", "1998"),
]


async def _graph():
    path = os.path.join(tempfile.mkdtemp(), "g.kuzu")
    graph = SelfGraph(store=KuzuStore(path), extractor=OracleExtractor(GOLD), schema=schema())
    await graph.__aenter__()
    result = await graph.insert.text(PAGE.text, source_id=PAGE.page_id, metadata={"subject": PAGE.title, "page_id": PAGE.page_id})
    ends = [(r.id, month_iso(int(r.properties["end"])), "stated-end") for r in result.relations if r.properties.get("end") is not None]
    assert await end_relations(graph, ends) == 4
    return graph


async def test_answers_from_the_graph():
    graph = await _graph()
    qa = GraphQA(graph, {PAGE.page_id: PAGE}, "fake/none", parser="rules", disambiguate=False)
    cases = {
        "Which team did Attaphol Buspakom play for between Apr 1987 and Nov 1988?": {"Port F.C", "Thailand national football team"},
        "Which team did Attaphol Buspakom play for in Mar 1990?": {"Pahang FA", "Thailand national football team"},
        "Which team did Attaphol Buspakom play for after Jun 1997?": {"Thailand national football team"},
    }
    for q, gold in cases.items():
        pred = await qa.answer(Question("q", q, list(gold), PAGE.page_id, "P54"))
        assert pred.route == "graph", pred
        assert pred.answer in gold, (q, pred.answer)
        assert pred.path and pred.path[0]["relation"] == "MEMBER_OF_TEAM"
    strict = GraphQA(graph, {PAGE.page_id: PAGE}, "fake/none", parser="rules", check_abstain=False)
    pred = await strict.answer(Question("q", "Which team did Attaphol Buspakom play for in Mar 2001?", [""], PAGE.page_id, "P54"))
    assert pred.route == "abstain" and pred.answer == ""
    # default: the subject's page is read once before refusing; here it states no answer either, so the graph still refuses
    from tenure.llm import register_fake
    from tenure.prompts import ANSWER_SYSTEM, ANSWER_USER

    q2 = "Which team did Attaphol Buspakom play for in Mar 2001?"
    register_fake("fake/none", ANSWER_SYSTEM, ANSWER_USER.format(context=PAGE.passages[0].render(), question=q2), "Answer: unanswerable")
    pred = await qa.answer(Question("q", q2, [""], PAGE.page_id, "P54"))
    assert pred.answer == "" and pred.route == "abstain"
    await graph.__aexit__(None, None, None)
