"""Donors per test query and how often one recording serves as a donor (appendix A, "Intervals and donors").

Donors were not all stored during the runs. This script draws them again with the rule and the seeds of the training
scripts. It needs the data, writes numbers only, and starts no training.

    python -m evaluation.donor_counts SPIKEGPT_MANIFEST [BART_DATA_DIR] [BRAINTRANSLATOR_PICKLE]

SPIKEGPT_MANIFEST is matched_manifest.csv in the output folder of controls/spikegpt/ee_continued.py.
Output: results/A/donors/{candidates,use}.csv and results/C/spikegpt_shared/test_queries.csv
"""
import csv
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
import paths

FIRST, LATER = (42, 123, 312, 2026, 3407), (101, 503, 907, 1613, 2027)


def norm(s):
    """Text normalisation of controls/spikegpt/ee_original.py."""
    return " ".join(str(s).casefold().split())


def donors(rows, key, target):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[key(r)].append(i)
    return [[j for j in groups[key(r)] if target(rows[j]) != target(r)] for r in rows]


def largest_use(parts, seed):
    """Same order of draws as in the training scripts: train, validation, test from one generator."""
    rng = np.random.default_rng(seed)
    for lists in parts:
        test = [int(rng.choice(c)) for c in lists if c]
    return max(Counter(test).values()), len(set(test)), len(test)


def write(path, header, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(lines)


def main():
    manifest = Path(sys.argv[1])
    bart = Path(sys.argv[2]) if len(sys.argv) > 2 else paths.WORK / "bart_adapter/data_v2"
    bt = Path(sys.argv[3]) if len(sys.argv) > 3 else paths.WORK / "braintranslator/audit_data.pkl"
    candidates, use = [], []

    with manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lists = donors(rows, lambda r: (r["task"], r["subject"], r["eeg_len"]), lambda r: norm(r["target"]))
    candidates += [("SpikeGPT", r["position"], len(c)) for r, c in zip(rows, lists) if r["eligible"] == "1"]
    write(paths.RESULTS / "C/spikegpt_shared/test_queries.csv", ("position", "task", "subject", "eligible"),
          [(r["position"], r["task"], r["subject"], r["eligible"]) for r in rows])

    data = [pickle.load((bart / f"{p}.pkl").open("rb")) for p in ("train", "val", "test")]
    parts = [donors(d, lambda r: (r["subject"], r["length"]), lambda r: r["text"]) for d in data]
    candidates += [("BART / Flan-T5", i, len(c)) for i, c in enumerate(parts[2]) if c]
    use += [("BART / Flan-T5", s, *largest_use(parts, s)) for s in FIRST + LATER]

    key = lambda r: (r["subject"], int(np.sum(r["mask"])))  # noqa: E731
    data, parts = pickle.load(bt.open("rb")), []
    for p in ("train", "dev", "test"):
        parts.append([c for c in donors(data[p], key, lambda r: r["reference"]) if c])
    candidates += [("BrainTranslator", i, len(c)) for i, c in enumerate(parts[2])]
    use += [("BrainTranslator", s, *largest_use(parts, s)) for s in FIRST]

    write(paths.RESULTS / "A/donors/candidates.csv", ("generator", "query", "donors"), candidates)
    write(paths.RESULTS / "A/donors/use.csv", ("generator", "seed", "largest_use", "different_donors", "queries"), use)


if __name__ == "__main__":
    main()
