#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
seeds=(13 29 47 71 89 107 131 151 173 197)
for dataset in atis snips; do
  for seed in "${seeds[@]}"; do
    target="outputs/drift/${dataset}/seed_${seed}/drift_metrics.csv"
    if [[ -f "$target" ]]; then
      echo "SKIP $dataset $seed"
      continue
    fi
    echo "START $dataset $seed $(date -Iseconds)"
    python -u src/drift_eval.py --dataset "$dataset" --seed "$seed" > "outputs/drift/${dataset}_${seed}.log" 2>&1
    echo "DONE $dataset $seed $(date -Iseconds)"
  done
done
echo "DRIFT COMPLETE $(date -Iseconds)"
