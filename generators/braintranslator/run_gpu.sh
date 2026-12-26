#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
loc() { python "$REPO/paths.py" "$1"; }
export CUDA_VISIBLE_DEVICES="$1"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
W="$(loc WORK)/extended_runs"
B="$(loc WORK)/bart_adapter"
P="$(loc WORK)/braintranslator"
PYB="$(loc PYTHON)"
PYP="$(loc PYTHON)"
seeds=(42 123 312 2026 3407)
for phase in base public; do
  if [[ "$phase" == base ]]; then
    modes=(eeg eye combined shuffle zero noise mask zero_length)
    cd "$B"
  else
    modes=(eeg eye combined shuffle zero noise)
    cd "$(loc EEG_TO_TEXT)"
  fi
  for s in "${!seeds[@]}"; do
    for m in "${!modes[@]}"; do
      if (( (s+m)%3+1 != $1 )); then continue; fi
      mode=${modes[$m]}; seed=${seeds[$s]}
      if [[ "$phase" == base ]]; then
        out="$B/results/extended_10ep/${mode}_seed${seed}"
        cmd=("$PYB" -u "$REPO/generators/bart/train_bart_extended.py" --mode "$mode" --seed "$seed" --epochs 10 --batch-size 16 --tag extended_10ep)
      else
        out="$P/results_extended_30ep/${mode}_seed${seed}"
        cmd=("$PYP" -u "$REPO/generators/braintranslator/run_extended_30ep.py" --mode "$mode" --seed "$seed")
      fi
      if [[ -s "$out/metrics.json" && -s "$out/predictions.csv" ]]; then echo "SKIP COMPLETE $phase $mode $seed"; continue; fi
      if [[ -e "$out" ]]; then echo "INCOMPLETE DIRECTORY: $out; stop to preserve"; exit 1; fi
      echo "START $phase $mode $seed $(date)"
      "${cmd[@]}" > "$W/logs/${phase}_${mode}_${seed}.log" 2>&1
      test -s "$out/metrics.json"; test -s "$out/predictions.csv"
      echo "COMPLETE $phase $mode $seed $(date)"
    done
  done
done
echo "ALL COMPLETE GPU $1"
