"""Crossed bootstrap intervals of T01, the no-code row of T04 and the top-1 column of T06.

Participants, reference sentences and training seeds are resampled with replacement; every input uses the same draw.
The SpikeGPT-based generator has one checkpoint, so it has no seed axis, and its shuffle is the mean over 20 donor maps.
"BART" is the first five training seeds, "BART, later seeds" the other five and "BART, ten seeds" all ten. "..., substitution":
models trained on EEG that receive the other input at test time only.
100,000 draws, numpy default_rng(0), restarted for each generator; 2.5 and 97.5 percentiles. CPU, under a minute.

    python -m evaluation.crossed_bootstrap            recompute and compare with results/Main/crossed_ci.csv
    python -m evaluation.crossed_bootstrap --draws N  fewer draws, for a quick look (not compared)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from paths import RESULTS  # noqa: E402

EXTRA = 2_000  # spare draws, used when a draw selects no query
SEEDS = [42, 123, 312, 2026, 3407]
LATER_SEEDS = [101, 503, 907, 1613, 2027]
MAPS = range(20261217, 20261237)
LABEL = dict(shuffle="Shuffle", noise="Noise", zero_length="Length only", eye="Eye tracking")


def load(path, inputs, seeds, pad):
    """seeds x inputs x queries x [matched words, precision denominator, output words, reference words, top-1]"""
    table = {}
    with (RESULTS / path).open(newline="") as f:
        for r in csv.DictReader(f):
            n = int(r["output_words"])
            row = [int(r["matched"]), max(1, n) if pad else n, n, int(r["reference_words"]), float(r["top1"])]
            table.setdefault((r.get("seed"), r["input"]), []).append(((r["subject"], int(r["sentence"])), row))
    keys = [k for k, _ in table[seeds[0], inputs[0]]]
    assert all([k for k, _ in table[s, m]] == keys for s in seeds for m in inputs)
    return keys, np.array([[[x for _, x in table[s, m]] for m in inputs] for s in seeds], float)


def join(parts, axis):
    """Joins arrays of load() that hold the same queries, along the seeds (0) or the inputs (1)."""
    assert all(k == parts[0][0] for k, _ in parts)
    return parts[0][0], np.concatenate([a for _, a in parts], axis)


def bootstrap(A, keys, draws):
    users, ui = np.unique([k[0] for k in keys], return_inverse=True)
    sents, ti = np.unique([k[1] for k in keys], return_inverse=True)
    S, M, Q, K = A.shape
    rng, N, U, T = np.random.default_rng(0), draws + EXTRA, len(users), len(sents)
    a = rng.multinomial(U, np.ones(U) / U, N).astype(float)
    b = rng.multinomial(T, np.ones(T) / T, N).astype(float)
    c = rng.multinomial(S, np.ones(S) / S, N).astype(float) if S > 1 else np.ones((N, 1))
    F = A.transpose(2, 0, 1, 3).reshape(Q, -1)

    def metrics(z, w):
        bleu = 100 * z[..., 0] / np.maximum(1, z[..., 1]) * np.minimum(1, np.exp(1 - z[..., 3] / np.maximum(1, z[..., 2])))
        return np.stack([bleu, 100 * z[..., 4] / w[:, None, None]], -1)

    point, out = metrics(A.sum(2)[None], np.array([float(Q)]))[0].mean(0), []
    for i in range(0, N, 2000):
        w = a[i:i + 2000][:, ui] * b[i:i + 2000][:, ti]
        ok = w.sum(1) > 0
        w = w[ok]
        v = metrics((w @ F).reshape(-1, S, M, K), w.sum(1))
        out.append((v * c[i:i + 2000][ok][:, :, None, None]).sum(1) / S)
    return point, np.concatenate(out)[:draws]


def run(draws):
    rows = []

    def add(family, contrast, metric, difference, x):
        lo, hi = np.quantile(x, [0.025, 0.975])
        rows.append(dict(family=family, contrast=contrast, metric=metric, difference=difference, ci_low=lo, ci_high=hi))

    adapter = ["eeg", "shuffle", "noise", "zero_length", "eye"]
    for family, path, inputs, pad in (("BART", "F/bart_adapter/items.csv", adapter, False), ("Flan-T5", "F/flan_routes/items.csv", adapter, False),
                                      ("BrainTranslator", "F/braintranslator/items_30ep.csv", ["eeg", "shuffle", "noise", "eye"], True)):
        keys, A = load(path, inputs, [str(s) for s in SEEDS], pad)
        point, V = bootstrap(A, keys, draws)
        for j, m in enumerate(inputs[1:], 1):
            add(family, "EEG - " + LABEL[m], "BLEU-1", point[0, 0] - point[j, 0], V[:, 0, 0] - V[:, j, 0])
        if family == "BART":
            add(family, "EEG - Shuffle", "Top-1", point[0, 1] - point[1, 1], V[:, 0, 1] - V[:, 1, 1])
    first, later = [str(s) for s in SEEDS], [str(s) for s in LATER_SEEDS]
    old, new = load("F/bart_adapter/items.csv", adapter, first, False), load("F/bart_adapter/items_later_seeds.csv", adapter, later, False)
    ten = join([old, new], 0)
    for family, (keys, A) in (("BART, later seeds", new), ("BART, ten seeds", ten)):
        point, V = bootstrap(A, keys, draws)
        for j, m in enumerate(adapter[1:], 1):
            add(family, "EEG - " + LABEL[m], "BLEU-1", point[0, 0] - point[j, 0], V[:, 0, 0] - V[:, j, 0])
    other = ["shuffle", "noise"]
    for family, eeg, folder, seeds, pad in (
            ("BART", (ten[0], ten[1][:, :1]), "bart", first + later, False),
            ("Flan-T5", load("F/flan_routes/items.csv", ["eeg"], first, False), "flan_t5", first, False),
            ("BrainTranslator", load("F/braintranslator/items_30ep.csv", ["eeg"], first, True), "braintranslator", first, True)):
        keys, A = join([eeg, load(f"F/substitution/{folder}/items.csv", other, seeds, pad)], 1)
        point, V = bootstrap(A, keys, draws)
        for j, m in enumerate(other, 1):
            add(family + ", substitution", "EEG - " + LABEL[m], "BLEU-1", point[0, 0] - point[j, 0], V[:, 0, 0] - V[:, j, 0])
    keys, A = load("C/spikegpt_shared/items.csv", ["eeg", "noise"] + [f"shuffle_{s}" for s in MAPS], [None], True)
    point, V = bootstrap(A, keys, draws)
    for i, metric in enumerate(("BLEU-1", "Top-1")):
        add("SpikeGPT", "EEG - Shuffle(20 maps)", metric, point[0, i] - point[2:, i].mean(), V[:, 0, i] - V[:, 2:, i].mean(1))
        add("SpikeGPT", "EEG - Noise", metric, point[0, i] - point[1, i], V[:, 0, i] - V[:, 1, i])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draws", type=int, default=100_000)
    a = p.parse_args()
    with (RESULTS / "Main/crossed_ci.csv").open(newline="") as f:
        stored = {(r["family"], r["contrast"], r["metric"]): r for r in csv.DictReader(f)}
    worst, rows = 0.0, run(a.draws)
    assert len(rows) == len(stored)
    for r in rows:
        s = stored[r["family"], r["contrast"], r["metric"]]
        gap = max(abs(r[k] - float(s[k])) for k in ("difference", "ci_low", "ci_high"))
        worst = max(worst, gap)
        print(f"{r['family']:30s} {r['contrast']:24s} {r['metric']:7s} {r['difference']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")
    if a.draws != 100_000:
        return 0
    print(f"largest gap to the stored values: {worst:.2e}")
    return 0 if worst < 1e-6 else 1


if __name__ == "__main__":
    sys.exit(main())
