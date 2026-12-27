#!/usr/bin/env bash
# CPU only: 12 of 32 cores, low priority, 4 threads per process (as in the original runs).
set -uo pipefail
C="$(cd "$(dirname "$0")" && pwd)"; PY="${EEG2TEXT_PYTHON:-python}"
D="$("$PY" "$C/../../../paths.py" WORK)/followup/injection_NR_TSR"; mkdir -p "$D/runs" "$D/logs"; cd "$D"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
go(){ local n=$1; shift; taskset -c 0-11 nice -n 10 "$PY" -u "$@" > "logs/$n.log" 2>&1; local e=$?; echo "$(date -Is) $n exit=$e" | tee -a STATUS.log; return $e; }
echo "$(date -Is) START" | tee -a STATUS.log
go Y5_SR "$C/y5_task.py" "$D/runs/Y5_SR" SR & a=$!; go Y9_SR_check "$C/y9_task.py" "$D/runs/Y9_SR_check" SR check & b=$!
wait $a; x=$?; wait $b; y=$?
if [ $x -ne 0 ] || [ $y -ne 0 ] || ! go compare "$C/compare.py"; then echo "$(date -Is) STOP: SR replay failed" | tee -a STATUS.log; exit 1; fi
go Y5_TSR "$C/y5_task.py" "$D/runs/Y5_TSR" TSR & go Y9_NR "$C/y9_task.py" "$D/runs/Y9_NR" NR & go Y9_TSR "$C/y9_task.py" "$D/runs/Y9_TSR" TSR & wait
echo "$(date -Is) END" | tee -a STATUS.log
