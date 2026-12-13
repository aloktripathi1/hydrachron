"""What every system returns for a question."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .llm import Usage


@dataclass
class Prediction:
    qid: str
    answer: str
    usage: Usage = field(default_factory=Usage)
    latency_s: float = 0.0  # wall time to answer this question, LLM time replayed from the cache when cached
    route: str = ""  # how the answer was reached (graph, abstain, fallback, rag)
    path: list[dict[str, Any]] = field(default_factory=list)  # graph path: subject -REL [start, end)-> object
    evidence: list[dict[str, Any]] = field(default_factory=list)  # source passages or quotes with offsets
    context_ids: list[str] = field(default_factory=list)  # retrieved passage ids, for retrieval metrics
    explanation: str = ""
    raw: str = ""

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["usage"] = self.usage.as_dict()
        return d
