# Every number in results/ comes from `make eval`. LLM calls are cached in .cache/llm.sqlite, so a rerun replays the
# same replies (and reports their original cost and latency) without spending anything; `make clean-cache` forces
# fresh calls.

PY ?= python3
SPLIT ?= test
SYSTEMS ?= vector,hybrid,vector_entity,gold_page,graph,graph_llm_time,graph_no_abstain,graph_rules,graph_oracle
TIMEQA_COMMIT = 38b05989070c1168b2bef3d5a2656afeeba763dc
HYDRADB_COMMIT ?= main

.PHONY: install data hydradb eval eval-quick eval-dev eval-human test clean-cache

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

# The full benchmark: official TimeQA hard test split, 3,078 questions, every system and ablation.
eval: data
	$(PY) -m tenure.cli eval --split $(SPLIT) --systems $(SYSTEMS)

# 200 questions over the same pooled corpus, for judges who want a cheap rerun.
eval-quick: data
	$(PY) -m tenure.cli eval --split $(SPLIT) --limit 200 --systems vector,hybrid,graph

# Development split (all tuning happened here, never on test).
eval-dev: data
	$(PY) -m tenure.cli eval --split dev --systems $(SYSTEMS)

# Human-paraphrased test questions: the parser must cope with free phrasing.
eval-human: data
	$(PY) -m tenure.cli eval --split human_test --systems vector,hybrid,gold_page,graph

test:
	$(PY) -m pytest -q

clean-cache:
	rm -rf .cache/llm.sqlite
