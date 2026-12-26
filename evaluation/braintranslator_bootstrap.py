import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

ROOT = Path("results_extended_30ep")
SEEDS = [42, 123, 312, 2026, 3407]
MODES = [
    "eeg", "eye", "combined", "shuffle",
    "noise", "zero"
]

B = 5000
rng = np.random.default_rng(42)

def words(s):
    return str(s).lower().split()

def overlap(a, b):
    return sum((Counter(a) & Counter(b)).values())

def f1(a, b):
    return 2 * overlap(a, b) / max(1, len(a)+len(b))

data = {}
keys = None
candidates = None

for seed in SEEDS:
    for mode in MODES:
        folder = ROOT / f"{mode}_seed{seed}"
        df = pd.read_csv(
            folder / "predictions.csv",
            keep_default_na=False
        ).sort_values(
            ["reference", "subject"]
        ).reset_index(drop=True)

        k = list(zip(df.reference, df.subject))

        assert len(set(k)) == len(k)

        if keys is None:
            keys = k
            candidates = sorted(set(df.reference))

        assert k == keys, (seed, mode)

        cw = [words(c) for c in candidates]
        ci = {c: i for i, c in enumerate(candidates)}
        rows = []

        for ref, pred in zip(df.reference, df.prediction):
            p, r = words(pred), words(ref)
            scores = np.array([f1(p, c) for c in cw])
            target = scores[ci[ref]]
            better = np.sum(scores > target)
            tied = np.sum(scores == target)

            rows.append([
                overlap(p, r),
                len(p),
                len(r),
                f1(p, r),
                1/tied if better == 0 else 0,
                1+better+(tied-1)/2
            ])

        data[seed, mode] = np.asarray(rows)

print("Aligned samples:", len(keys))
print("Unique sentences:", len(candidates))

groups = [
    np.array([i for i, k in enumerate(keys) if k[0] == c])
    for c in candidates
]

def metrics(x):
    m, h, r = x[:, :3].sum(axis=0)
    denominator = np.maximum(1, x[:,1]).sum()
    bleu = 100*m/max(1,denominator)*min(
        1, np.exp(1-r/max(1,h))
    )
    return np.array([
        bleu,
        x[:,3].mean(),
        x[:,4].mean()*100,
        x[:,5].mean()
    ])

# Confirm exact agreement with original metrics.
for (seed, mode), x in data.items():
    old = json.loads(
        (ROOT / f"{mode}_seed{seed}" /
         "metrics.json").read_text()
    )

    expected = [
        old["bleu1"],
        old["retrieval_top1"]*100,
        old["mean_rank"]
    ]

    assert np.allclose(
        metrics(x)[[0, 2, 3]], expected
    ), (seed, mode, metrics(x), expected)

print("ALL ORIGINAL METRICS VERIFIED")

point = {
    m: np.mean(
        [metrics(data[s,m]) for s in SEEDS], axis=0
    )
    for m in MODES
}

boot = {
    m: np.zeros((B,4))
    for m in MODES
}

for b in range(B):
    ids = rng.integers(
        0, len(groups), len(groups)
    )
    idx = np.concatenate([groups[i] for i in ids])

    for m in MODES:
        boot[m][b] = np.mean([
            metrics(data[s,m][idx])
            for s in SEEDS
        ], axis=0)

names = [
    "BLEU1", "TokenF1",
    "RetrievalTop1_pct", "MeanRank"
]

pairs = [
    ("eeg", "noise"),
    ("eeg", "shuffle"),
    ("eeg", "zero"),
    ("combined", "eye")
]

rows = []

for a,b in pairs:
    delta = boot[a] - boot[b]
    lo, hi = np.percentile(
        delta, [2.5,97.5], axis=0
    )

    for j, name in enumerate(names):
        rows.append({
            "comparison": f"{a}-{b}",
            "metric": name,
            "difference": point[a][j]-point[b][j],
            "CI_lower": lo[j],
            "CI_upper": hi[j],
            "CI_contains_zero": lo[j]<=0<=hi[j]
        })

out = pd.DataFrame(rows)
out.to_csv("results_extended_30ep/bootstrap_paired_ci.csv", index=False)

print(out.round(5).to_string(index=False))
print("BOOTSTRAP COMPLETE")
