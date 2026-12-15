#!/usr/bin/env bash
# The whole experiment in budget order. Needs OPENROUTER_API_KEY. Every LLM call is cached in .cache/llm.sqlite, and
# MAX_SPEND_USD (default 1.8) is a hard cap enforced in tenure/llm.py across all runs that share .cache/spend.json.
#
#   1. cost estimate        (free)
#   2. smoke + tuning set   (300 seeded dev questions, 244 pages)   -> results/dev300-small/
#   3. extraction quality   (recall and IoU against annotated stints)
#   4. final test run, once (3,078 questions)                       -> results/test/
#   5. extras on 500 seeded test questions, if budget remains       -> results/test500/
# Tune between steps 2 and 4 by editing tenure/prompts.py, tenure/graph/*.py, then rerun step 2 (only changed prompts
# cost money, because unchanged calls replay from the cache). Never edit code after looking at test errors.
set -euo pipefail
: "${OPENROUTER_API_KEY:?export OPENROUTER_API_KEY first}"
export MAX_SPEND_USD="${MAX_SPEND_USD:-1.8}"
PY="${PY:-python}"

make estimate PY="$PY"
make eval-quick PY="$PY"
$PY -m tenure.graph.quality --split dev --namespace timeqa-dev300-small --dir results/dev300-small --ids-file subsets/dev300.txt
if [ "${FINAL:-0}" = "1" ]; then
  make eval PY="$PY"
  make eval-extras PY="$PY" || echo "extras stopped (spend cap or error); headline table is complete"
  $PY -m app.snapshot export --namespace timeqa-test --source extracted --model "$($PY -c "import yaml;print(yaml.safe_load(open('configs/default.yaml'))['extract_llm'])")"
fi
cat .cache/spend.json
