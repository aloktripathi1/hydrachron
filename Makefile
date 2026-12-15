# Every number in results/ comes from `make eval`. LLM calls are cached in .cache/llm.sqlite, so a rerun replays the
# same replies (and reports their original cost and latency) without spending anything; `make clean-cache` forces
# fresh calls.

PY ?= python3
SPLIT ?= test
# The headline systems run on every test question; the oracle graph costs no LLM calls.
SYSTEMS ?= vector,hybrid,graph,graph_oracle
# Extra baselines and ablations run on the committed 500-question sample (subsets/test500.txt).
EXTRAS ?= vector_entity,gold_page,graph_llm_time,graph_strict,graph_rank_only,graph_llm_parse
TIMEQA_COMMIT = 38b05989070c1168b2bef3d5a2656afeeba763dc
HYDRADB_COMMIT ?= main

.PHONY: install data hydradb estimate eval eval-extras eval-quick eval-dev eval-human demo test clean-cache

install:
	$(PY) -m pip install -e ".[dev]"

data: data/Time-Sensitive-QA/dataset/test.hard.json

data/Time-Sensitive-QA/dataset/test.hard.json:
	mkdir -p data
	git clone https://github.com/wenhuchen/Time-Sensitive-QA data/Time-Sensitive-QA
	cd data/Time-Sensitive-QA && git checkout -q $(TIMEQA_COMMIT)

# A local HydraDB node (graph-node from source, or Docker), token written to .hydradb/auth-token.
hydradb:
	./scripts/start_hydradb.sh

# Token and dollar estimate per stage, before anything is spent.
estimate:
	$(PY) -m tenure.estimate --model $$($(PY) -c "import yaml;print(yaml.safe_load(open('configs/default.yaml'))['llm'])") --answer-out 130

# The full benchmark: official TimeQA hard test split, 3,078 questions. Run it once, after tuning on dev.
eval: data
	$(PY) -m tenure.cli eval --split $(SPLIT) --systems $(SYSTEMS)

# Extra baselines and ablations on a seeded 500-question sample of the test split (same corpus, same graph build).
eval-extras: data
	$(PY) -m tenure.cli eval --split test --ids-file subsets/test500.txt --systems $(EXTRAS)

# Smoke test and tuning set: 300 seeded dev questions over the 244 pages behind them. Never touches test.
eval-quick: data
	$(PY) -m tenure.cli eval --split dev --ids-file subsets/dev300.txt --corpus questions --systems vector,hybrid,graph

# Development split (all tuning happened here, never on test).
eval-dev: data
	$(PY) -m tenure.cli eval --split dev --systems $(SYSTEMS)

# Human-paraphrased test questions: the parser must cope with free phrasing.
eval-human: data
	$(PY) -m tenure.cli eval --split human_test --systems vector,hybrid,gold_page,graph

demo:
	$(PY) -m uvicorn app.main:app --port 8000

test:
	$(PY) -m pytest -q

clean-cache:
	rm -rf .cache/llm.sqlite
