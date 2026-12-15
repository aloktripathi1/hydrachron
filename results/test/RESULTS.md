# Results: test

| System | EM | 95% CI | F1 | EM (answerable) | Abstain recall | $/question (query) | $/question (incl. build) | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|
| Vector RAG (dense top-k) | 47.1 | 45.4-48.9 | 55.0 | 48.6 | 38.5 | 0.00010 | 0.00010 | 3.01 | 7.98 |
| **HydraChron (SelfGraph)** | 48.7 | 47.1-50.5 | 57.7 | 52.6 | 26.7 | 0.00005 | 0.00028 | 3.05 | 9.92 |
| Gold graph (annotated facts, graph ceiling) (oracle) | 98.2 | 97.7-98.7 | 98.5 | 98.5 | 96.6 | 0.00000 | 0.00000 | 0.35 | 0.91 |

Paired exact McNemar test, HydraChron vs vector: HydraChron right and baseline wrong on 433 questions, the reverse on 385; p = 1.00e-01.
