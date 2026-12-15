# Development results (tuning sample, not the benchmark)

300 seeded dev questions (`subsets/dev300.txt`) over the 244 pages behind them, one model for every system
(`openrouter/mistralai/mistral-small-3.2-24b-instruct`), Kuzu store. This is the sample all tuning used, over a smaller
corpus than the official test split, so it is easier than the benchmark. Extraction on these pages recovers 59.5% of the
annotated stints (mean interval IoU 0.63).

| System | EM | 95% CI | F1 | EM (answerable) | Abstain recall | $/question (query) | $/question (incl. build) | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|
| Vector RAG (dense top-k) | 49.0 | 43.3-54.7 | 57.8 | 49.4 | 45.5 | 0.00010 | 0.00010 | 2.75 | 11.58 |
| Hybrid RAG (BM25 + dense + rerank) | 48.0 | 42.3-53.7 | 56.4 | 48.7 | 42.4 | 0.00011 | 0.00011 | 4.53 | 12.84 |
| **HydraChron (SelfGraph)** | 46.3 | 41.0-52.0 | 58.7 | 49.4 | 21.2 | 0.00005 | 0.00012 | 2.65 | 10.84 |

Paired exact McNemar test, HydraChron vs vector: HydraChron right and baseline wrong on 30 questions, the reverse on 38; p = 3.96e-01.

Reading: on answerable questions HydraChron ties vector RAG (49.4 EM) with a higher F1, at about half the query cost
because most questions are parsed by templates and answered by a graph read with no LLM call. It loses on abstention
(21.2% vs 45.5% recall on unanswerable questions): extraction errors give stints with guessed ends that overlap the asked
window, so the graph answers where it should refuse. The official test run is reported in `results/test/RESULTS.md`.
