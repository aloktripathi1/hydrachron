"""Prompts shared by every system, so baselines and the graph answer under the same instructions."""

from __future__ import annotations

import re

from .ontology import catalog

ANSWER_SYSTEM = (
    "You answer time-sensitive factual questions using only the provided context.\n"
    "Think step by step: find every fact about the subject in the context, work out the time span each fact held, "
    "and check which ones overlap the time asked about. 'Between A and B' means at some point in that range; "
    "'before X' means at some point before X; 'after X' means at some point after X.\n"
    "The answer is a short name copied from the context (a team, position, person, organization or place), "
    "not a sentence. If several answers hold at that time, give the one best supported.\n"
    "If the context does not say what held at that time, the answer is: unanswerable.\n"
    "End with one final line in the form:\nAnswer: <answer>"
)

ANSWER_USER = "Context:\n\"\"\"\n{context}\n\"\"\"\n\nQuestion: {question}"

_NO_ANSWER = {"unanswerable", "unknown", "none", "n/a", "not stated", "not mentioned", "no answer", "cannot be determined"}


def final_answer(text: str) -> str:
    """Pull the final answer out of a reasoning reply; map refusals to the empty string TimeQA scores as no answer."""
    matches = re.findall(r"^\s*\**answer\**\s*:\s*(.+?)\s*$", text, re.I | re.M)
    ans = matches[-1] if matches else text.strip().splitlines()[-1] if text.strip() else ""
    ans = ans.strip().strip("*").strip().strip('"').strip("'").rstrip(".").strip()
    if ans.lower().strip(" .") in _NO_ANSWER or ans.lower().startswith("unanswerable"):
        return ""
    return ans


PARSE_SYSTEM = (
    "You turn a question about a person, organization or thing into a graph lookup.\n"
    "Return JSON with keys:\n"
    '  "subject": the entity the question is about, as named in the question, without descriptors '
    '(e.g. "German physicist Sabine Hossenfelder" -> "Sabine Hossenfelder"),\n'
    '  "relations": the one to three most likely relation types from the list below, best first.\n'
    "Relation types:\n" + catalog()
)

PARSE_USER = "Question: {question}"


EXTRACT_SYSTEM = (
    "You build a timeline of time-bounded facts from an encyclopedia article.\n"
    "The article's main subject is given. Extract every fact about the subject that held over a period of time "
    "and fits one of the relation types below. Make one entry per stint: if the subject was at the same place twice, "
    "that is two entries.\n"
    "For each entry return:\n"
    '  "relation": one relation type from the list,\n'
    '  "object": the other entity, named exactly as the article names it at its most specific mention '
    "(copy the words; do not paraphrase or translate),\n"
    '  "object_type": a short type (Team, Position, Organization, Person, Place, Party, School, ...),\n'
    '  "aliases": other names the article uses for the object (may be empty),\n'
    '  "start": when it began, as "YYYY", "Mon YYYY" or "D Mon YYYY", or null if unknown,\n'
    '  "end": when it ended in the same format, "present" if the article says it is ongoing, or null if unknown,\n'
    '  "end_basis": "stated" if the article gives the end, "implied" if the end follows from the next event '
    '(e.g. "then moved to X in 1989" ends the previous stint in 1989), "ongoing", or "unknown",\n'
    '  "quote": the shortest verbatim sentence or clause of the article that supports the entry.\n'
    "Rules: never invent a date the article does not support; do not copy dates from one stint to another; "
    "a single year like \"in 1990\" gives start 1990 and end 1990; keep positions specific "
    '("Minister of Finance", not "minister"). Only use the relation types listed.\n'
    'Return JSON: {"subject_type": one of Person, Organization, Team, Place, Position or Thing, "facts": [ ... ]}\n'
    "Relation types:\n" + catalog()
)

EXTRACT_USER = "Main subject: {subject}\n\nArticle:\n\"\"\"\n{text}\n\"\"\""
