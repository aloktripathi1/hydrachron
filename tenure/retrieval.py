"""Passage retrieval for the RAG baselines: dense, BM25, reciprocal-rank fusion and cross-encoder reranking."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from .data import Passage
from .embed import Embedder, Reranker

_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Index:
    def __init__(self, passages: Sequence[Passage], embedder: Embedder) -> None:
        self.passages = list(passages)
        self.texts = [p.render() for p in self.passages]
        self.embedder = embedder
        self.vecs = embedder.embed(self.texts)
        self.bm25 = BM25Okapi([tokens(t) for t in self.texts])
        self.by_page: dict[str, list[int]] = {}
        for i, p in enumerate(self.passages):
            self.by_page.setdefault(p.page_id, []).append(i)
        titles = sorted(self.by_page)
        self._title_ids = titles
        self._title_bm25 = BM25Okapi([tokens(t.rsplit("/", 1)[-1].replace("_", " ")) for t in titles])

    def dense(self, query: str, k: int, among: list[int] | None = None) -> list[int]:
        q = self.embedder.embed([query], query=True)[0]
        if among is None:
            scores = self.vecs @ q
            return list(np.argsort(-scores)[:k])
        sub = np.array(among)
        scores = self.vecs[sub] @ q
        return [int(sub[i]) for i in np.argsort(-scores)[:k]]

    def sparse(self, query: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokens(query))
        return list(np.argsort(-scores)[:k])

    def hybrid(self, query: str, k: int, pool: int = 40, rrf_k: int = 60) -> list[int]:
        fused: dict[int, float] = {}
        for ranking in (self.dense(query, pool), self.sparse(query, pool)):
            for rank, i in enumerate(ranking):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (rrf_k + rank + 1)
        return [i for i, _ in sorted(fused.items(), key=lambda x: -x[1])[:k]]

    def rerank(self, query: str, ids: list[int], k: int, reranker: Reranker | None) -> list[int]:
        if reranker is None or not ids:
            return ids[:k]
        scores = reranker.scores(query, [self.texts[i] for i in ids])
        return [ids[j] for j in np.argsort(-np.array(scores))[:k]]

    def page_for(self, query: str) -> str:
        """The page whose title best matches the query (entity routing for the entity-filtered baseline)."""
        scores = self._title_bm25.get_scores(tokens(query))
        return self._title_ids[int(np.argmax(scores))]
