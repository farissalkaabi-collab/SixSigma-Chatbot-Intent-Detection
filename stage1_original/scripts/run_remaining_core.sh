#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
seeds=(13 29 47 71 89 107 131 151 173 197)
for dataset in atis snips; do
  for seed in "${seeds[@]}"; do
    if [ ! -f "outputs/runs/$dataset/word_baseline/seed_$seed/metrics.json" ]; then
      echo "START word $dataset $seed $(date -Is)"; python src/baselines.py --dataset "$dataset" --seed "$seed" > "outputs/runs/${dataset}_word_${seed}.log"; echo "DONE word $dataset $seed $(date -Is)"
    fi
    for profile in standard distilled_no_aug full_dmaic; do
      if [ ! -f "outputs/runs/$dataset/$profile/seed_$seed/metrics.json" ]; then
        echo "START $dataset $seed $profile $(date -Is)"; python scripts/run_one.py --dataset "$dataset" --seed "$seed" --profile "$profile" > "outputs/runs/${dataset}_${profile}_${seed}.log"; echo "DONE $dataset $seed $profile $(date -Is)"
      fi
    done
  done
done
echo "CORE COMPLETE $(date -Is)"
