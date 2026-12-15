"""Load TimeQA: questions, the pooled document corpus, passages, and the crowd-annotated facts.

Data comes from https://github.com/wenhuchen/Time-Sensitive-QA at a pinned commit (``make data``). Every system reads
the same corpus: the union of the Wikipedia pages behind a split's questions, split into the passages TimeQA itself
ships (``paragraphs``, at most ~100 words each, titled by section).
"""

from __future__ import annotations

import gzip
import json
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(os.environ.get("TENURE_DATA", Path(__file__).resolve().parent.parent / "data" / "Time-Sensitive-QA" / "dataset"))
RELATIONS_JSON = DATA_DIR / ".." / "relations.json"
SPLITS = {
    "test": "test.hard.json",
    "dev": "dev.hard.json",
    "human_test": "human_test.hard.json",
    "test_easy": "test.easy.json",
    "dev_easy": "dev.easy.json",
}
ANNOTATED = {"test": "annotated_test.json", "dev": "annotated_dev.json", "human_test": "human_annotated_test.json"}


@dataclass
class Question:
    qid: str
    question: str
    targets: list[str]
    page_id: str  # e.g. /wiki/Attaphol_Buspakom; analysis and the gold-page ceiling only
    pid: str  # Wikidata property behind the question; analysis only, never read at inference


@dataclass
class Passage:
    pid: str
    page_id: str
    title: str
    section: str
    text: str

    def render(self) -> str:
        head = self.title if not self.section or self.section == self.title else f"{self.title} > {self.section}"
        return f"[{head}] {self.text.strip()}"


@dataclass
class Page:
    page_id: str
    title: str
    passages: list[Passage] = field(default_factory=list)

    @property
    def text(self) -> str:
        """The page as one document, section titles as markdown headings so chunkers keep sections apart."""
        out, last = [f"# {self.title}"], None
        for p in self.passages:
            if p.section and p.section != last and p.section != self.title:
                out.append(f"\n## {p.section}")
                last = p.section
            out.append(p.text.strip())
        return "\n".join(out)


def _read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gzip" or path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            return json.load(f)
        return [json.loads(line) for line in f if line.strip()]


def _targets(raw) -> list[str]:
    if isinstance(raw, str):  # some dumps stringify the list
        import ast

        raw = ast.literal_eval(raw)
    return [str(t) for t in raw] or [""]


def _paragraphs(raw) -> list[dict]:
    if isinstance(raw, str):
        import ast

        raw = ast.literal_eval(raw)
    return raw


SUBSET_DIR = Path(__file__).resolve().parent.parent / "subsets"


def sample_ids(split: str, n: int, seed: int) -> list[str]:
    """A seeded random sample of question ids, in file order. Drawn from ids alone: no answers or errors are read."""
    import random

    ids = [row["idx"] for row in _read_jsonl(DATA_DIR / SPLITS[split])]
    return sorted(random.Random(seed).sample(ids, n), key=ids.index)


def load_ids(path: str | Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith("#")]


def load_split(
    split: str, limit: int | None = None, ids: list[str] | None = None, corpus: str = "split"
) -> tuple[list[Question], dict[str, Page]]:
    """Questions of a split and the corpus they are answered over.

    ``corpus="split"`` pools every page of the split (the benchmark setting). ``corpus="questions"`` pools only the
    pages behind the selected questions: a smaller, easier corpus used for cheap tuning on dev, never for reporting."""
    rows = _read_jsonl(DATA_DIR / SPLITS[split])
    questions: list[Question] = []
    pages: dict[str, Page] = OrderedDict()
    for row in rows:
        page_id, pid, _ = (row["idx"].split("#") + ["", ""])[:3]
        questions.append(Question(row["idx"], row["question"], _targets(row["targets"]), page_id, pid))
        if page_id not in pages:
            paras = _paragraphs(row["paragraphs"])
            title = paras[0]["title"] if paras else page_id.rsplit("/", 1)[-1].replace("_", " ")
            page = Page(page_id, _page_title(page_id))
            for i, para in enumerate(paras):
                page.passages.append(Passage(f"{page_id}#p{i}", page_id, page.title, para.get("title", title), para["text"]))
            pages[page_id] = page
    if ids is not None:
        keep = set(ids)
        questions = [q for q in questions if q.qid in keep]
    if limit is not None:
        questions = questions[:limit]
    if corpus == "questions":
        used = {q.page_id for q in questions}
        pages = OrderedDict((k, v) for k, v in pages.items() if k in used)
    return questions, pages


def _page_title(page_id: str) -> str:
    from urllib.parse import unquote

    return unquote(page_id.rsplit("/", 1)[-1]).replace("_", " ")


def all_passages(pages: dict[str, Page]) -> list[Passage]:
    return [p for page in pages.values() for p in page.passages]


# ---- annotated facts (oracle graph and extraction quality) --------------------------------------------------


@dataclass
class GoldStint:
    page_id: str
    pid: str
    obj: str
    start: str  # TimeQA time string: "1985" or "May 1995"
    end: str


def load_annotations(split: str) -> list[GoldStint]:
    """Crowd-annotated time-evolving facts, merged so each (page, relation, object) run of periods is one stint."""
    rows = json.load(open(DATA_DIR / ANNOTATED[split], encoding="utf-8"))
    out: list[GoldStint] = []
    for row in rows:
        page_id = row.get("link") or row["index"].split("#")[0]
        pid = row.get("type") or row["index"].split("#")[1]
        open_runs: dict[str, GoldStint] = {}
        for (start, end), answers in row["questions"]:
            names = {re.sub(r"\s+", " ", a["answer"]).strip() for a in answers if a.get("answer")}
            for name in list(open_runs):
                run = open_runs[name]
                if name in names and run.end == start:
                    run.end = end  # contiguous: extend
                else:
                    out.append(open_runs.pop(name))
            for name in names:
                if name not in open_runs:
                    open_runs[name] = GoldStint(page_id, pid, name, start, end)
        out.extend(open_runs.values())
    return out
