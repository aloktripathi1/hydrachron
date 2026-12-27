# HydraChron: who held what, when

**Every head remembers when.**

RAG finds the passage that looks right. It can't tell you it stopped being true. HydraChron (Python package: `tenure`) turns
documents into a timeline graph of people and organizations, using SelfGraph, and answers "who held what, when" with the
answer, the graph path, and the source quote. If nothing held at the time asked about, it says so instead of guessing.

Industry: **due diligence and KYC.** The analyst's question is "Was this person a minister, director or chair at any
point while this deal happened?" See [docs/gtm.md](docs/gtm.md).

Benchmark: **TimeQA, hard mode, official test split** (Chen et al., NeurIPS 2021 Datasets track). 3,078 questions over
749 real Wikipedia pages, gold answers, about 15% unanswerable, scored with TimeQA's own EM/F1 code.

**Try it:** `make demo` (or the Docker image below) serves a page where you ask a question about a person, an
organization or a team at a date, and get the answer, the path (subject, relation, window), a timeline with the matched
stint highlighted, and the source quote. It has a KYC mode (who chaired or held position X at date Y) and a co-tenure
view. It reads an embedded Kuzu snapshot of the graph and calls no LLM.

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

HydraChron moves steps 2 to 4 into the data structure:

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
  Q[Question] --> P[Parse: templates first, LLM only if none matches; time window by rule]
  P --> R[entities.find subject]
  R --> S[relations.list valid_from/valid_to]
  S -->|one hit| T[Answer + path + quote]
  S -->|several hits| W[LLM picks among only those stints and their quotes]
  W --> T
  S -->|stints exist, none overlap| X[Read the subject's page once]
  X -->|page states nothing either| U[Abstain, with the timeline as proof]
  X -->|page has an answer| T
  S -->|no stints| V[Graph-routed RAG on the subject's page]
```

- **Extraction** (`tenure/graph/extractor.py`) plugs into SelfGraph's `extractor=` hook. SelfGraph chunks and stores
  the page, writes entities (with the page as external id), one relation per stint (effective time = start), and
  evidence quotes with character offsets. Objects resolve across pages, so "Conservative Party" is one node for every
  MP who belonged to it.
- **Ends** (`tenure/graph/ends.py`): SelfGraph only ends a relation through supersede. HydraChron writes the same
  retirement at the stated end time, so SelfGraph's range reads see when a stint stopped. Proposed upstream as
  `relations.end()` in [docs/upstream-pr.md](docs/upstream-pr.md).
- **Answering** (`tenure/graph/qa.py`): time windows are parsed by rule (`tenure/timeparse.py`), never by the LLM. The
  question's subject and relation come from TimeQA's published question templates; the LLM parses only a question no
  template matches. The subject resolves to the entity that is a page's own subject (objects of other pages carry the
  same names). One overlapping stint is the answer. Several are ranked by Jaccard overlap with the window (open
  windows: the stint nearest the boundary; unstated starts rank last), and the LLM then chooses among only those
  candidates and their source quotes. When no stint overlaps, the subject's page is read once before refusing, because
  extraction recall is imperfect.
- **Connected parties** (`hydrachron cotenure "Port F.C" "between Jan 1987 and Dec 1988"`): everyone with a stint at an
  organization during a window, across all documents.

### Store: HydraDB or Kuzu

SelfGraph runs on HydraDB (`store: hydradb`) or on embedded Kuzu (`store: kuzu`). **All numbers in this repo were
produced on Kuzu**: the machine that ran the experiment had no Docker and no way to build `graph-node` (it needs apt
packages and root). `make hydradb` is there for anyone who can run it; the code path is the same `GraphStore`
interface, and only `store:` in `configs/default.yaml` changes.

## Fair comparison protocol

| Held equal | How |
|---|---|
| Text | Every system reads the same pooled corpus: the 749 test pages, split into TimeQA's own passages (20,557). |
| LLM | One model answers for every system: `openrouter/mistralai/mistral-small-3.2-24b-instruct` (`configs/default.yaml`), same answer prompt (`tenure/prompts.py`), temperature 0, brief step-by-step reasoning allowed for all. Extraction and question parsing use the same model. |
| Context budget | 8 passages for every RAG system. |
| Refusal | Every system may answer "unanswerable", scored as TimeQA scores it (empty prediction). |
| Metric | TimeQA's `utils.py` EM/F1, copied verbatim (`tenure/scoring.py`), max over gold targets. |
| Split | Official `test.hard.json`. All development on a seeded 300-question dev sample (`subsets/dev300.txt`); test run once, no code change after looking at test output. |

Systems in the table:

| System | What it isolates |
|---|---|
| Vector RAG | Dense top-8 over the corpus. The baseline the challenge names. |
| Hybrid RAG | BM25 + dense, fused, cross-encoder reranked. A tuned RAG, not a strawman. |
| Vector RAG routed to the subject's page | How much of the gain is only entity routing. |
| Gold page in context | Retrieval is perfect; only the LLM's reading and date reasoning remain. Oracle. |
| HydraChron | The system. |
| Ablation: graph timeline, LLM does the dates | Same graph read, but the LLM decides the overlap. Isolates the value of computing time in the graph. |
| Ablation: strict abstention | Refuse as soon as no stint overlaps, without the page check. |
| Ablation: no abstention | When nothing overlaps, always fall back to RAG. |
| Ablation: rank only | Several overlapping stints are ranked by the graph, with no LLM choice. |
| Ablation: LLM parser | The LLM parses every question instead of templates first. |
| Gold graph | The crowd-annotated facts loaded through the same pipeline. The graph's ceiling; the gap to HydraChron is extraction error. Oracle. |

Systems are split into two tiers by budget. The headline tier (vector, hybrid, HydraChron) runs on all 3,078 test questions. The extra systems and ablations run on a fixed 500-question sample drawn with `random.Random(0)` from question ids alone (`subsets/test500.txt`, committed), over the same pooled corpus and the same graph build. Their paired comparisons are on those 500 questions only.

Cost is reported per question twice: query only, and including the one-off graph build spread over the questions.
Latency is p50/p95 wall time per question.

## Model and cost

One model answers for every system and builds the graph. Chosen from OpenRouter's live price list
(`https://openrouter.ai/api/v1/models`, fetched when this was set up), among models that accept JSON output:

| Model | $/M prompt | $/M completion | Note |
|---|---|---|---|
| **mistralai/mistral-small-3.2-24b-instruct** | 0.075 | 0.20 | **chosen**: cheapest instruction-tuned model with JSON output that is strong at extraction |
| google/gemma-3-27b-it | 0.08 | 0.16 | close second; weaker system-prompt adherence |
| google/gemini-2.5-flash-lite | 0.10 | 0.40 | estimated core run $1.92, over budget |
| openai/gpt-4.1-nano | 0.10 | 0.40 | same price as flash-lite |
| deepseek/deepseek-chat | 0.32 | 0.89 | |
| qwen/qwen-2.5-72b-instruct | 0.36 | 0.40 | |
| openai/gpt-4.1-mini | 0.40 | 1.60 | |

(`google/gemini-2.0-flash-001` was not in the list.) The embedder (`BAAI/bge-base-en-v1.5`) and reranker
(`ms-marco-MiniLM-L-6-v2`) are local fastembed models and cost nothing. Whether Mistral Small 3.2 is good enough at
the extraction JSON is measured, not assumed: step 3 of `scripts/run_all.sh` reports extraction recall and IoU on dev,
and if it is poor the first fallback is `google/gemini-2.5-flash-lite` (change `llm` and `extract_llm`).

**Budget: 2 USD total, hard cap 1.8.** `tenure/llm.py` sums the dollar cost OpenRouter reports for every call (else
tokens times the price above), persists the total in `.cache/spend.json`, books a pessimistic cost before each call so
concurrent calls cannot jointly overshoot, and raises `SpendLimitExceeded` before a call that would pass
`MAX_SPEND_USD`. Cached replies are free. The running total prints after every system and graph build.

Estimate before spending (`make estimate`; prompt tokens counted from the real pages and prompts, 15% margin, replies
assumed 130 tokens for reasoning answers, 20% of graph questions assumed to fall back to RAG):

| Stage | Prompt tokens | Completion tokens | Est. USD |
|---|---|---|---|
| extraction (all pages) | 3.11M | 0.39M | 0.310 |
| vector | 3.13M | 0.46M | 0.327 |
| hybrid | 3.13M | 0.46M | 0.327 |
| graph (parse + fallback share) | 3.71M | 0.23M | 0.325 |
| vector_entity (500 subsample) | 0.51M | 0.07M | 0.053 |
| gold_page (500 subsample) | 1.54M | 0.07M | 0.131 |
| graph_llm_time (500 subsample) | 0.73M | 0.10M | 0.074 |
| graph_no_abstain (500 subsample) | 0.65M | 0.05M | 0.058 |

Core full-test run (extraction, vector, hybrid, graph): **$1.29 estimated**. Shrink order if the plan went over: drop
`gold_page` and `vector_entity` from the full run (done: they run on the 500-question sample), run the other extras on
that sample (done), then use a cheaper model (done: that is why the model above is not Gemini Flash-Lite). Tuning runs on the
300-question dev sample over its own 244 pages (a smaller, easier corpus, used for iteration only) and stops at 1.0 USD
or when gains flatten.

## Results

Official hard test split, 3,078 questions, one model for every system (`mistral-small-3.2-24b-instruct`), Kuzu store.
`make eval` writes `results/test/RESULTS.md` and `metrics.json` (slices by time expression and by relation).

| System | EM | 95% CI | F1 | EM (answerable) | Abstain recall | Query $/question | With build $/question | LLM calls/question |
|---|---|---|---|---|---|---|---|---|
| Vector RAG (dense top-8) | 47.1 | 45.4-48.9 | 55.0 | 48.6 | **38.5** | 0.00010 | 0.00010 | 1.00 |
| **HydraChron** | **48.7** | 47.1-50.5 | **57.7** | **52.6** | 26.7 | **0.00005** | 0.00028 | 0.57 |
| Gold graph (annotated facts), **oracle ceiling, not a result** | 98.2 | 97.7-98.7 | 98.5 | 98.5 | 96.6 | 0 | 0 | 0 |

What this does and does not show:

- HydraChron is ahead of vector RAG by 1.6 EM points, and by 4 points on questions that have an answer. The paired exact
  McNemar test gives **p = 0.10** (HydraChron right and vector wrong on 433 questions, the reverse on 385), so the EM
  difference is **not statistically significant** at the 0.05 level. The answerable-question gap is larger and its
  interval does not overlap vector's, but it is a slice, not the headline test.
- HydraChron is **worse at refusing** unanswerable questions (26.7% vs 38.5% recall). Extraction sometimes guesses an end
  date that makes a stint overlap a window it should not.
- Per question, HydraChron's queries cost half as much (a graph read needs no LLM call for most questions), but the
  one-off graph build cost $0.70 (about $0.00023 per question over the 3,078 questions), so **with the build amortized it
  costs more per question than vector RAG** on a split this size. Latency is similar (p50 3.1 s vs 3.0 s, p95 9.9 s vs 8.0 s;
  latencies are those of the original calls, replayed from the cache).
- On relations a due-diligence analyst screens (roles, employers, boards, ownership, party), the two are tied (45.3 vs 45.7
  EM). The gain is on the other relations (51.5 vs 48.3), and on "before X" questions (42.9 vs 36.1). Sports-team
  questions are 28% of the split.
- The gold graph shows the graph read, the interval arithmetic and the abstention rule are sound when the graph is right.
  The gap between it and HydraChron is extraction error: extraction recovers 59.5% of annotated stints on dev (mean IoU 0.63).
  The oracle is a ceiling, never the headline.
- The model is a 24B model chosen to fit a 2 USD budget. Absolute numbers would be higher with a stronger one.

Hybrid RAG (BM25 + dense + rerank) ran on the 500-question sample only (see the table below), because its CPU retrieval
step and the remaining budget did not allow the full split.

**The same 500 test questions, all three systems** (`subsets/test500.txt`, seeded sample; `python scripts/subset_report.py`):

| System | EM | 95% CI | F1 | EM (answerable) | Abstain recall | Query $/question |
|---|---|---|---|---|---|---|
| Vector RAG | 46.8 | 42.4-51.0 | 55.6 | 47.8 | 41.1 | 0.00010 |
| **Hybrid RAG (BM25 + dense + rerank)** | **50.2** | 45.8-54.6 | 58.7 | 50.8 | **46.6** | 0.00010 |
| HydraChron | 48.0 | 43.4-52.6 | **59.2** | 50.6 | 32.9 | **0.00005** |

**HydraChron does not beat the tuned hybrid baseline.** On these 500 questions hybrid RAG is 2.2 EM points ahead of
HydraChron (McNemar p = 0.37, not significant) and refuses unanswerable questions more often. HydraChron has the best F1
and the lowest query cost. The hybrid latency in `results/test500/RESULTS.md` was measured with several CPU-bound
processes competing for the same cores, so it is not comparable with the other rows.

So the supportable claim is narrower than "graph beats RAG": on the full split HydraChron is ahead of plain vector RAG by
1.6 EM points (not significant), clearly ahead on questions that have an answer, and cheaper per query, while a tuned
hybrid retriever is as good or better on EM, mainly because the graph answers too often when nothing held. The
extraction step, not the graph read, is the limit (the gold graph reaches 98.2 EM).

**Against published TimeQA hard results.** Prior work reports on the same official hard test split, but in an easier
setting: the model is **fine-tuned on TimeQA's training set** and **given the question's own Wikipedia page**. HydraChron is
zero-shot (no training on TimeQA at all) and has to find the right page itself among all 749 test pages.

| System | Setting | EM | F1 |
|---|---|---|---|
| BigBird (Chen et al., 2021) | fine-tuned, gold page given | 42.4 | 50.9 |
| FiD (Chen et al., 2021) | fine-tuned, gold page given | 46.8 | 54.6 |
| DocTime (Mathur et al., 2022) | fine-tuned, gold page given | 48.2 | 56.4 |
| Longformer + TML (Chen et al., 2023) | fine-tuned, gold page given | 48.7 | 58.5 |
| LongT5-ERR (Su et al., 2023), best published fine-tuned | fine-tuned, gold page given | **54.0** | **62.0** |
| **HydraChron** | **zero-shot, open 749-page corpus, 24B model** | 48.7 | 57.7 |

Source: Su et al., *Fusing Temporal Graphs into Transformers for Time-Sensitive Question Answering*, Findings of EMNLP 2023,
Table 2. HydraChron matches the original TimeQA baselines (above FiD and DocTime, level with Longformer + TML on EM) without
any training data and without being handed the page, at $0.0003 per question including the graph build. It does **not**
reach the best published number (LongT5-ERR, 54.0 EM). The settings differ, so this is context, not a leaderboard claim.

The development tuning sample (300 seeded dev questions over their own 244 pages) is in [docs/dev-results.md](docs/dev-results.md).
Tuning stopped when the gains flattened; the test split was run once and no code was changed after looking at its output.

## Run it

```bash
python3 -m venv .venv && . .venv/bin/activate
make install PY=python          # Python 3.10+; the system Python may refuse pip without a venv
make data                       # TimeQA at a pinned commit
make test                       # offline unit and end-to-end tests
cp .env.example .env            # add OPENROUTER_API_KEY
make estimate                   # token and dollar estimate per stage, free
make eval-quick                 # smoke test + tuning set: 300 seeded dev questions, vector/hybrid/graph
FINAL=1 scripts/run_all.sh      # or: make eval && make eval-extras  (test split, run once)
make demo                       # http://localhost:8000
hydrachron ask "Which position did Crispin Blunt hold in Feb 2011?"
hydrachron cotenure "Port F.C" "between Jan 1987 and Dec 1988"
```

**Time and cost of `make eval` from scratch** (8 CPU cores, OpenRouter, `OPENROUTER_API_KEY` is the only key needed; the
embedder and reranker are local): about 30 minutes to embed the 20,557 passages, about 40 minutes of graph extraction at
concurrency 48, then answering. Hybrid RAG's CPU retrieval adds roughly 1.5 hours on the full split. Total LLM spend for
vector, HydraChron and the graph build is about $1.5. `make eval-quick` (dev sample) takes about 25 minutes cold and costs
about $0.35. `python -m tenure.llm` prints the running spend and `python -m tenure.llm --resync` rebuilds it from the cache.

All LLM calls are cached in `.cache/llm.sqlite` with their original token counts, cost and latency. Shipping that
file makes `make eval` reproduce every number without an API key. `make hydradb` starts a local HydraDB node (graph-node
on PATH, `HYDRADB_BUILD=1` with Rust, or Docker); then set `store: hydradb`.

### Demo, Docker and deploy

`app/data/snapshot.json.gz` is a SelfGraph `export_snapshot` of the graph HydraChron extracted from the 749 test pages
(7 MB); `app/snapshot.py` restores it into embedded Kuzu when the image builds, and the page footer says which model
extracted it. Extraction is automatic, so some stints are wrong; the demo's examples were checked against the annotated
facts. To serve the gold-annotated graph instead: `python -m app.snapshot export --namespace timeqa-test-oracle --source gold`.

```bash
docker build -t hydrachron . && docker run -p 8000:8000 hydrachron
```

Render: New > Blueprint, pick this repo; it reads `render.yaml` (Docker runtime, free plan, health check `/healthz`). Fly: `fly launch --copy-config
--now` reads `fly.toml`. No secrets are needed because the demo calls no LLM.

## Limits, stated plainly

- TimeQA is Wikipedia, not KYC filings; 28% of test questions are about sports teams. The headline number is the full
  split; the KYC-relevant slice is reported separately.
- Year-only bounds follow TimeQA's convention (a year means January 1; see `timeparse.py`). A product shows such
  boundaries as uncertain.
- The graph answers only relation types in the ontology (`tenure/ontology.py`); anything else falls back to RAG.
- Extras and ablations run on a 500-question seeded sample, not the full split. Tuning used a 300-question dev sample
  over a 244-page corpus, which is easier than the full 749-page test corpus.
- The model is a cheap 24B model chosen to fit a 2 USD budget. Absolute numbers would be higher with a stronger model;
  the comparison holds the model fixed across systems.
- All runs use Kuzu, not HydraDB (see above).
- The demo page's quotes for the gold snapshot are located by matching the object and years in the page text; the gold
  graph itself carries no quotes.

## Credits

TimeQA data and metric: Chen, Wang and Wang, *A Dataset for Answering Time-sensitive Questions* (BSD-3-Clause).
Built on [SelfGraph](https://github.com/hydra-db/selfgraph) and [HydraDB](https://github.com/hydra-db/hydradb).
