"""Run order and schedule selection of the Flan-T5 adapter experiments.

    python generators/flan_t5/run_schedule.py x3    first schedule    (seeds 42, 123, 312)
    python generators/flan_t5/run_schedule.py x3b   sensitivity-gated schedule (seeds 42, 123, 312)
    python generators/flan_t5/run_schedule.py y3    two more seeds (2026, 3407) with the x3b schedule, pooled over 5 seeds

Run them in this order on one visible GPU (CUDA_VISIBLE_DEVICES). This file replaces the original controllers, which
also waited for a free GPU, took server-wide locks and packed the results. The order of the runs, the pilot grid and the
selection rules are the same; the training code is in x3.py, x3b.py and y3.py. The selection functions were checked
against the stored pilot table; this file itself has not been used for a full training run.
"""
import argparse
import csv
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import paths

FOLLOWUP = paths.WORK / "followup"
ROOTS = {"x3": FOLLOWUP / "T5_adapter_1217", "x3b": FOLLOWUP / "T5_adapter_1220_X3b",
         "y3": FOLLOWUP / "T5_adapter_1220_X3b_seeds5"}
GATE = 0.20
SCALES = ("s1", "sE")


def select_x3(grid):
    """Lowest validation loss; ties go to the lower learning rate, then the earlier epoch."""
    return min(grid, key=lambda r: (r["val_loss"], r["lr"], r["epochs"]))


def select_x3b(table):
    """Among rows whose aligned-30% validation gap is at least GATE: lowest natural-EEG validation loss.
    Ties go to the lower learning rate, then scale s1, then the earlier epoch. None if no row passes."""
    passing = [r for r in table if r["gap_val_top1"] >= GATE]
    if not passing:
        return None
    return min(passing, key=lambda r: (r["natural_val_loss"], r["lr"], SCALES.index(r["scale_arm"]), r["epochs"]))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snapshot():
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id="google/flan-t5-base", allow_patterns=[
        "config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "spiece.model"]))


class Runner:
    def __init__(self, stage, model):
        self.stage, self.root, self.model = stage, ROOTS[stage], model
        self.env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                    "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1"}

    def call(self, tag, *args):
        print("RUNNING", tag, flush=True)
        with (self.root / "logs" / f"{tag}.log").open("x") as log:
            subprocess.run([sys.executable, "-u", str(HERE / f"{self.stage}.py"), *map(str, args)],
                           env=self.env, stdout=log, stderr=subprocess.STDOUT, check=True)

    def worker(self, tag, *args):
        self.call(tag, "worker", self.root, self.model, *args)

    def aggregate(self):
        self.call("aggregate", "aggregate", self.root)


def run(stage):
    m = importlib.import_module(stage)
    assert m.sha(m.SRC) == m.SH and m.sha(m.PREV) == m.PH
    root = ROOTS[stage]
    if root.exists():
        raise SystemExit(f"{root} exists")
    if stage == "x3":
        model = snapshot()
    else:
        before = ROOTS["x3" if stage == "x3b" else "x3b"]
        assert (before / "COMPLETE.json").is_file(), f"run the previous stage first: {before}"
        model = Path((before / "snapshot_path.txt").read_text().strip())
        assert sha(model / "model.safetensors") == json.loads((before / "model_manifest.json").read_text())["sha256"]
    for folder in ("logs", "pilot", "scales"):
        (root / folder).mkdir(parents=True)
    (root / "snapshot_path.txt").write_text(f"{model}\n")
    m.write(root / "model_manifest.json", dict(repo="google/flan-t5-base", revision=model.name, sha256=sha(model / "model.safetensors")))
    for seed in m.SEEDS:
        m.base(seed)
    r = Runner(stage, model)

    if stage == "x3":
        grid = []
        for lr in m.LRS:
            for epochs in (1, 2, 3):
                r.worker(f"pilot_lr{lr:g}_ep{epochs}", "natural", 0, "eeg", 42, lr, epochs, 1)
                history = m.get(root / "pilot" / f"lr{lr:g}_ep{epochs}" / "pilot_history.json")
                assert len(history) == epochs
                grid.append(dict(lr=lr, epochs=epochs, val_loss=history[-1]["val_loss"]))
        best = select_x3(grid)
        m.write(root / "schedule.json", dict(**best, grid=grid))
        for seed in m.SEEDS:
            for route, rho, mode in m.CONDITIONS:
                r.worker(m.name(route, rho, mode, seed), route, rho, mode, seed, best["lr"], best["epochs"], 0)
        r.aggregate()
        return

    for seed in m.SEEDS:                       # input scale of every seed, before any training
        r.worker(f"scale_seed{seed}", "natural", 0, "eeg", seed, m.LRS[0], 1, "s1", 0, 1)
    m.write(root / "scale.json", {str(s): m.get(root / "scales" / f"seed{s}.json") for s in m.SEEDS})

    if stage == "x3b":
        table = []
        for lr in m.LRS:
            for arm in m.SCALES:
                for epochs in m.EPOCHS:
                    rep = {}
                    for route, rho, mode in m.PILOT_CONDITIONS:
                        name = m.name(route, rho, mode, 42)
                        r.worker(f"pilot_lr{lr:g}_{arm}_ep{epochs}_{name}", route, rho, mode, 42, lr, epochs, arm, 1, 0)
                        rep[route, mode] = m.get(m.pilot_dir(root, lr, arm, epochs) / name / "run_report.json")
                    nat, eeg, shuffled = rep["natural", "eeg"], rep["aligned", "eeg"], rep["aligned", "shuffle"]
                    gap = eeg["val_top1"] - shuffled["val_top1"]
                    table.append(dict(lr=lr, scale_arm=arm, epochs=epochs, scale_value_seed42=nat["scale_value"],
                                      natural_val_loss=nat["val_loss"], aligned30_eeg_val_top1=eeg["val_top1"],
                                      aligned30_shuffle_val_top1=shuffled["val_top1"], gap_val_top1=gap, gate_pass=gap >= GATE,
                                      K_val=nat["K_val"], chance_val=1 / nat["K_val"]))
        with (root / "pilot_table.csv").open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        best = select_x3b(table)
        if best is None:
            m.write(root / "schedule.json", dict(selected=None))
            raise SystemExit("no schedule passed the sensitivity gate; the rule is to stop here")
        m.write(root / "schedule.json", dict(lr=best["lr"], epochs=best["epochs"], scale_arm=best["scale_arm"], selected_row=best))
    else:
        shutil.copy2(ROOTS["x3b"] / "schedule.json", root / "schedule.json")
        best = m.get(root / "schedule.json")

    for seed in m.SEEDS:
        for route, rho, mode in m.CONDITIONS:
            r.worker(m.name(route, rho, mode, seed), route, rho, mode, seed, best["lr"], best["epochs"], best["scale_arm"], 0, 0)
    r.aggregate()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(ROOTS))
    run(p.parse_args().stage)
