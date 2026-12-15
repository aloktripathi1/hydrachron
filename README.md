# HydraChron: who held what, when

**Every head remembers when.**

**RAG finds the passage that looks right. It can't tell you it stopped being true.**

HydraChron (code name Tenure, the Python package) turns documents into a timeline graph of people and organizations, using SelfGraph on HydraDB, and answers
"who held what, when" with the answer, the graph path, and the source quote. If nothing held at the time asked
about, it says so instead of guessing.

Industry: **due diligence and KYC.** The analyst's question is "Was this person a minister, director or chair at any
point while this deal happened?" See [docs/gtm.md](docs/gtm.md).

Benchmark: **TimeQA, hard mode, official test split** (Chen et al., NeurIPS 2021 Datasets track). 3,078 questions over
749 real Wikipedia pages, gold answers, about 15% unanswerable, scored with TimeQA's own EM/F1 code.

## Why a graph wins here

TimeQA hard questions never repeat the dates in the text. The page says "joined Port in 1985, played for the club
until 1989"; the question asks about "between Apr 1987 and Nov 1988". To answer, a system has to:

1. find the right person among 749 similar biographies,
2. find every stint of the right kind, including ones in other paragraphs,
3. decide which stints overlap the window, and
4. refuse when none does.

Vector RAG handles step 1 poorly (similar bios crowd the top-k), step 2 partially (date sentences embed alike), and
leaves steps 3 and 4 to the LLM, which is where LLMs are weakest. Published numbers show the gap even with the right
page handed over: GPT-4 drops from 71.6 EM on easy to 54.6 on hard ([AdapTime, 2026](https://arxiv.org/abs/2604.24175)).

Tenure moves steps 2 to 4 into the data structure:

```
Attaphol Buspakom --MEMBER_OF_TEAM [Jan 1985 → Jan 1989)--> Port F.C          "He played for the club until 1989"
Attaphol Buspakom --MEMBER_OF_TEAM [Jan 1989 → Jan 1991)--> Pahang FA
Attaphol Buspakom --MEMBER_OF_TEAM [Jan 1985 → Jan 1998)--> Thailand national football team
```

"Which team did he play for between Apr 1987 and Nov 1988?" becomes one SelfGraph read:

```python
graph.relations.list(from_entity=subject, type="MEMBER_OF_TEAM", valid_from="1987-04-01", valid_to="1988-12-01")
```

SelfGraph returns the stints valid at any point in that range. No similarity search, no LLM date arithmetic.

## Architecture

```mermaid
flowchart LR
  A[Wikipedia page] -->|insert.text, source_id| B[SelfGraph]
  B -->|extractor hook: one LLM call per page| C[Stints: relation, object, start, end, quote]
  C --> D[(HydraDB: entities, relations with effective time, chunks, evidence)]
  C -->|stated ends| E[relations end at stated time]
  E --> D
  Q[Question] --> P[Parse: subject, relation types; time window by rule]
  P --> R[entities.find subject]
  R --> S[relations.list valid_from/valid_to]
  S -->|hits| T[Best overlap → answer + path + quote]
  S -->|stints exist, none overlap| U[Abstain, with the timeline as proof]
  S -->|no stints| V[Graph-routed RAG on the subject's page]
```

- **Extraction** (`tenure/graph/extractor.py`) plugs into SelfGraph's `extractor=` hook. SelfGraph chunks and stores
  the page, writes entities (with the page as external id), one relation per stint (effective time = start), and
  evidence quotes with character offsets. Objects resolve across pages, so "Conservative Party" is one node for every
  MP who belonged to it.
- **Ends** (`tenure/graph/ends.py`): SelfGraph only ends a relation through supersede. Tenure writes the same
  retirement at the stated end time, so SelfGraph's range reads see when a stint stopped. Proposed upstream as
  `relations.end()` in [docs/upstream-pr.md](docs/upstream-pr.md).
- **Answering** (`tenure/graph/qa.py`): time windows are parsed by rule (`tenure/timeparse.py`), never by the LLM.
- **Connected parties** (`tenure cotenure "Port F.C" "between Jan 1987 and Dec 1988"`): everyone with a stint at an
  organization during a window, across all documents.

## Fair comparison protocol

| Held equal | How |
|---|---|
| Text | Every system reads the same pooled corpus: the 749 test pages, split into TimeQA's own passages (20,557). |
| LLM | One model answers for every system (`configs/default.yaml`), same answer prompt (`tenure/prompts.py`), temperature 0, step-by-step reasoning allowed for all. |
| Context budget | 8 passages for every RAG system. |
| Refusal | Every system may answer "unanswerable", scored as TimeQA scores it (empty prediction). |
| Metric | TimeQA's `utils.py` EM/F1, copied verbatim (`tenure/scoring.py`), max over gold targets. |
| Split | Official `test.hard.json`. All development on `dev.hard.json`; test run once. |

Systems in the table:

| System | What it isolates |
|---|---|
| Vector RAG | Dense top-8 over the corpus. The baseline the challenge names. |
| Hybrid RAG | BM25 + dense, fused, cross-encoder reranked. A tuned RAG, not a strawman. |
| Vector RAG routed to the subject's page | How much of the gain is only entity routing. |
| Gold page in context | Retrieval is perfect; only the LLM's reading and date reasoning remain. Oracle. |
| Tenure | The system. |
| Ablation: graph timeline, LLM does the dates | Same graph read, but the LLM decides the overlap. Isolates the value of computing time in the graph. |
| Ablation: no abstention | When nothing overlaps, fall back to RAG instead of refusing. |
| Ablation: template parser | No LLM at query time at all. |
| Gold graph | The crowd-annotated facts loaded through the same pipeline. The graph's ceiling; the gap to Tenure is extraction error. Oracle. |

Cost is reported per question twice: query only, and including the one-off graph build spread over the questions.
Latency is p50/p95 wall time per question.

## Results

`make eval` writes `results/test/RESULTS.md` and `metrics.json` (with slices by time expression and by relation,
including the KYC-relevant relations alone).

<!-- RESULTS:START -->
Gold graph through the full pipeline (no LLM; Kuzu store; template parser), official hard test split:
see `results/test/RESULTS.md`. The LLM-backed rows fill in when `make eval` runs with an API key.
<!-- RESULTS:END -->

## Run it

```bash
make install          # Python 3.10+
make data             # TimeQA at a pinned commit
make hydradb          # local HydraDB node; prints HYDRADB_URI / HYDRADB_TOKEN_FILE for .env
cp .env.example .env  # add your LLM key
make eval             # every system, official test split
make eval-quick       # 200 questions, three systems
python -m tenure.demo --system graph   # results/test/demo-graph.html: answers with path, timeline, quote
tenure ask "Which position did Crispin Blunt hold in Feb 2011?"
```

All LLM calls are cached in `.cache/llm.sqlite` with their original token counts, cost and latency. Shipping that
file makes `make eval` reproduce every number without an API key.

## Limits, stated plainly

- TimeQA is Wikipedia, not KYC filings; 28% of test questions are about sports teams. The headline number is the full
  split; the KYC-relevant slice is reported separately.
- Year-only bounds follow TimeQA's convention (a year means January 1; see `timeparse.py`). A product shows such
  boundaries as uncertain.
- The graph answers only relation types in the ontology (`tenure/ontology.py`); anything else falls back to RAG.

## Credits

TimeQA data and metric: Chen, Wang and Wang, *A Dataset for Answering Time-sensitive Questions* (BSD-3-Clause).
Built on [SelfGraph](https://github.com/hydra-db/selfgraph) and [HydraDB](https://github.com/hydra-db/hydradb).
