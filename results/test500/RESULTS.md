# Results: test500

| System | EM | 95% CI | F1 | EM (answerable) | Abstain recall | $/question (query) | $/question (incl. build) | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|
| Vector RAG (dense top-k) | 46.8 | 42.4-51.0 | 55.6 | 47.8 | 41.1 | 0.00010 | 0.00010 | 2.94 | 7.46 |
| Hybrid RAG (BM25 + dense + rerank) | 50.2 | 45.8-54.6 | 58.7 | 50.8 | 46.6 | 0.00010 | 0.00010 | 17.34 | 30.42 |
| **HydraChron (SelfGraph)** | 48.0 | 43.4-52.6 | 59.2 | 50.6 | 32.9 | 0.00005 | 0.00028 | 2.79 | 9.39 |
| Gold graph (annotated facts, graph ceiling) (oracle) | 97.8 | 96.4-99.0 | 98.1 | 98.4 | 94.5 | 0.00000 | 0.00000 | 0.32 | 0.91 |

Paired exact McNemar test, HydraChron vs hybrid: HydraChron right and baseline wrong on 57 questions, the reverse on 68; p = 3.71e-01.
