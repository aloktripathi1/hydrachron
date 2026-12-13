"""RAG baselines. All share the answer prompt, the LLM and the passages; only what reaches the context differs.

- ``vector``: dense top-k over the pooled corpus. The baseline the challenge names.
- ``hybrid``: BM25 + dense fused with reciprocal rank, then a cross-encoder rerank. A strong tuned RAG.
- ``vector_entity``: dense top-k restricted to the page whose title best matches the question. Shows how much of the
  graph's gain is only entity routing.
- ``gold_page``: the question's own page, whole. An oracle ceiling for reading: retrieval is perfect.
"""

from __future__ import annotations

import time

from ..base import Prediction
from ..data import Page, Question
from ..embed import Reranker
from ..llm import complete
from ..prompts import ANSWER_SYSTEM, ANSWER_USER, final_answer
from ..retrieval import Index


class RAGSystem:
    def __init__(self, mode: str, index: Index, pages: dict[str, Page], model: str, k: int = 8, reranker: Reranker | None = None, pool: int = 40) -> None:
        self.mode, self.index, self.pages, self.model, self.k, self.reranker, self.pool = mode, index, pages, model, k, reranker, pool

    def context(self, q: Question) -> tuple[list[str], str]:
        idx = self.index
        if self.mode == "gold_page":
            page = self.pages[q.page_id]
            return [p.pid for p in page.passages], page.text
        if self.mode == "vector":
            ids = idx.dense(q.question, self.k)
        elif self.mode == "hybrid":
            ids = idx.rerank(q.question, idx.hybrid(q.question, self.pool, pool=self.pool), self.k, self.reranker)
        elif self.mode == "vector_entity":
            ids = idx.dense(q.question, self.k, among=idx.by_page[idx.page_for(q.question)])
        else:
            raise ValueError(self.mode)
        return [idx.passages[i].pid for i in ids], "\n\n".join(idx.texts[i] for i in ids)

    async def answer(self, q: Question) -> Prediction:
        t0 = time.perf_counter()
        ids, ctx = self.context(q)
        t_ret = time.perf_counter() - t0
        reply = await complete(self.model, ANSWER_SYSTEM, ANSWER_USER.format(context=ctx, question=q.question))
        return Prediction(
            q.qid,
            final_answer(reply.text),
            usage=reply.usage,
            latency_s=t_ret + reply.usage.latency_s,
            route="rag",
            context_ids=ids,
            raw=reply.text,
        )
