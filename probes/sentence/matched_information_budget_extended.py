import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import json
import re
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import brentq
from scipy.special import xlogy
_paths.use('probes.py')
import probes as P
from frp_probes import nce_bits

ROOT = _paths.WORK/'reading'
HOME = _paths.WORK

def canon(s):
    return re.sub(r"\s+", " ", str(s)).strip()

def required_bits(p, K):
    if p <= 1/K:
        return 0.0
    h = -(xlogy(p, p) + xlogy(1-p, 1-p))/np.log(2)
    return np.log2(K)-h-(1-p)*np.log2(K-1)

def conditional_ceiling(bits, K):
    b = np.clip(bits, 0, np.log2(K))
    if b <= 0:
        return 1/K
    if b >= np.log2(K):
        return 1.0
    return brentq(
        lambda p: required_bits(p, K)-b,
        1/K, 1.0
    )

subj = P.load("SR")
names, X, ET, texts, nw = P.sentence_matrix(subj, "mean")

lookup = {}
for j, t in enumerate(texts):
    lookup.setdefault(canon(t), []).append(j)

datasets = {
    "model_audit": HOME / "bart_adapter/results/extended_10ep",
    "public_audit": HOME / "braintranslator/results_extended_30ep"
}

rows = []

for audit, folder in datasets.items():
    p = folder / "eeg_seed42/predictions.csv"
    df = pd.read_csv(p, keep_default_na=False)

    refs = sorted(set(df.reference))
    K = len(refs)

    mapping = {
        r: lookup[canon(r)][0]
        for r in refs
        if len(lookup.get(canon(r), [])) == 1
    }

    print(audit, "CANDIDATES:", K)
    print("EXACT UNIQUE MATCH:", len(mapping))

    if len(mapping) != K:
        print("UNMATCHED OR AMBIGUOUS:",
              [r for r in refs if r not in mapping])
        print("SKIP: candidate identity not verified")
        continue

    ids = np.array([mapping[r] for r in refs])
    refidx = {r: j for j, r in enumerate(refs)}

    for kind, M, log in [
        ("EEG", X, True),
        ("ET", ET, False)
    ]:
        Z = P.normalize(M, log=log, detrend=10)
        sims = []
        hits = []
        used = []

        for i, sub in enumerate(names):
            others = np.delete(Z, i, axis=0)
            T = np.nanmean(others, axis=0)[ids]

            if not np.isfinite(T).all():
                continue

            me = df[df.subject == sub]

            for r in me.reference:
                a = refidx[r]
                q = Z[i, ids[a]]

                if not np.isfinite(q).all():
                    continue

                if kind == "EEG":
                    sim = P.corr_rows(q[None], T)[0]
                else:
                    sim = -((q[None]-T)**2).sum(1)

                target = sim[a]
                better = np.sum(sim > target)
                ties = np.sum(sim == target)

                hits.append(1/ties if better == 0 else 0)
                sims.append((sim, a))
                used.append((sub, r))

        if not sims:
            print("NO VALID QUERIES", audit, kind)
            continue

        bits = nce_bits(sims)
        probe_top1 = np.mean(hits)

        mode = "eeg" if kind == "EEG" else "eye"
        top1 = []

        for seed in [42, 123, 312, 2026, 3407]:
            m = folder / f"{mode}_seed{seed}/metrics.json"

            if m.exists():
                d = json.loads(m.read_text())
                top1.append(d["retrieval_top1"])

        gen_top1 = np.mean(top1) if top1 else np.nan

        result = {
            "audit": audit,
            "input": kind,
            "candidates": K,
            "probe_queries": len(sims),
            "model_queries": len(df),
            "query_coverage": len(sims)/len(df),
            "probe_bits_per_sentence": bits,
            "probe_top1_pct": probe_top1*100,
            "chance_pct": 100/K,
            "conditional_ceiling_pct":
                conditional_ceiling(bits, K)*100,
            "generator_top1_pct": gen_top1*100,
            "generator_min_required_bits":
                required_bits(gen_top1, K),
            "generator_seeds_completed": len(top1)
        }

        rows.append(result)
        print(json.dumps(result, indent=2))

out = pd.DataFrame(rows)
out.to_csv(
    ROOT / "results/matched_information_budget_extended.csv",
    index=False
)

print(out.to_string(index=False))
print("INFORMATION BUDGET COMPLETE")
