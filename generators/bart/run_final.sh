#!/bin/bash
set -e
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
loc() { python "$REPO/paths.py" "$1"; }
cd "$(loc WORK)/bart_adapter"
mkdir -p logs

export CUDA_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

for seed in 42 123 312 2026 3407
do
    for mode in eeg eye combined shuffle zero noise mask zero_length
    do
        echo "START: $mode seed=$seed $(date)"

        python -u "$REPO/generators/bart/train_bart_final.py" \
            --mode "$mode" \
            --seed "$seed" \
            --epochs 1 \
            --batch-size 16 \
            --tag final \
            > "logs/final_${mode}_${seed}.log" 2>&1

        echo "COMPLETE: $mode seed=$seed $(date)"
    done
done

echo "ALL 40 EXPERIMENTS COMPLETE"
