#!/bin/bash
set -e
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
loc() { python "$REPO/paths.py" "$1"; }
cd "$(loc EEG_TO_TEXT)"

export CUDA_VISIBLE_DEVICES="$1"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

gpu="$1"
index=0

modes=(eeg eye combined shuffle zero noise)
seeds=(42 123 312 2026 3407)

for s in "${!seeds[@]}"
do
    for m in "${!modes[@]}"
    do
        assigned=$(( (m + s) % 3 + 1 ))

        if [ "$assigned" -eq "$gpu" ]
        then
            index=$((index+1))

            echo "START GPU=$gpu RUN=$index/10 MODE=${modes[$m]} SEED=${seeds[$s]} $(date)"

            python -u "$REPO/generators/braintranslator/run_required_5ep.py" \
                --mode "${modes[$m]}" \
                --seed "${seeds[$s]}"

            echo "COMPLETE GPU=$gpu RUN=$index/10 $(date)"
        fi
    done
done

echo "ALL 10 RUNS COMPLETE GPU=$gpu"
