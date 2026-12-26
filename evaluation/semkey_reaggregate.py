"""Y1b direct-route subgroup analysis. No model loading or inference."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

METRICS = ("4way", "recipient_preference")
B = 5000
SEED = 20261220

def run(source, output):
    source = Path(source)
    output = Path(output)
    assert not output.exists(), f"Refusing to overwrite {output}"
    with ZipFile(source) as z:
        assert z.testzip() is None
        design = json.loads(z.read("design.json"))
        original = json.loads(z.read("summary.json"))
        seeds = design["seeds"]
        assert len(seeds) == 20 and design["bootstrap_seed"] == SEED
        with np.load(io.BytesIO(z.read("plan.npz")), allow_pickle=False) as p:
            eligible = p["eligible"].copy()
            full_retained = p["retained"].copy()
        m = pd.read_csv(z.open("manifest.csv"), keep_default_na=False)
        q = pd.read_csv(z.open("paired_queries.csv"))
    assert np.array_equal(m.position, np.arange(len(m)))
    assert set(m.dataset.unique()) == {"ZuCo1", "ZuCo2"}
    assert np.array_equal(np.flatnonzero(full_retained.any(0)), eligible)
    q = q[(q.route == "direct_only") & q.metric.isin(METRICS)]
    assert not q.duplicated(["seed", "position", "metric"]).any()
    arrays = {metric: q[q.metric == metric].pivot(
        index="seed", columns="position", values="delta"
    ).reindex(index=seeds, columns=eligible).to_numpy() for metric in METRICS}
    for a in arrays.values():
        assert np.array_equal(np.isfinite(a), full_retained[:, eligible])
    subjects = (m.dataset.astype(str) + "|" + m.subject.astype(str)).to_numpy()
    refs = m.target.map(lambda s: " ".join(str(s).casefold().split())).to_numpy()
    results, map_rows = [], []
    for corpus in ("all", "ZuCo1", "ZuCo2"):
        subset = np.ones(len(eligible), dtype=bool) if corpus == "all" else m.dataset.to_numpy()[eligible] == corpus
        ix = eligible[subset]
        retained = full_retained[:, ix]
        su, si = np.unique(subjects[ix], return_inverse=True)
        re, ri = np.unique(refs[ix], return_inverse=True)
        rng = np.random.default_rng(SEED)
        W, attempts = [], 0
        while len(W) < B:
            attempts += 1
            assert attempts < 100000
            w = (np.bincount(rng.integers(len(su), size=len(su)), minlength=len(su))[si]
                 * np.bincount(rng.integers(len(re), size=len(re)), minlength=len(re))[ri])
            if np.all(retained @ w > 0):
                W.append(w)
        W = np.stack(W).astype(float)
        den = W @ retained.T
        for metric, full_a in arrays.items():
            a = full_a[:, subset]
            means = np.nanmean(a, axis=1)
            boot = ((W @ np.nan_to_num(a).T) / den).mean(1)
            lo, hi = np.quantile(boot, [.025, .975])
            mean = means.mean()
            if corpus == "all":
                old = original["direct_only_" + metric]
                assert np.allclose([mean, lo, hi], [old["mean"], *old["ci95"]], atol=1e-12, rtol=0)
            results.append(dict(corpus=corpus, route="direct_only", metric=metric,
                                mean=float(mean), ci_low=float(lo), ci_high=float(hi),
                                mean_pp=float(mean*100), ci_low_pp=float(lo*100), ci_high_pp=float(hi*100),
                                subjects=len(su), unique_recipient_positions=len(ix),
                                unique_normalized_references=len(re), map_query_pairs=int(retained.sum()),
                                n_maps=len(seeds), min_queries_per_map=int(retained.sum(1).min()),
                                max_queries_per_map=int(retained.sum(1).max()),
                                positive_maps=int((means>0).sum()), bootstrap_draws=B,
                                bootstrap_attempts=attempts, detected=bool(lo>0)))
            for j, seed in enumerate(seeds):
                map_rows.append(dict(corpus=corpus, metric=metric, seed=seed,
                                     n_queries=int(retained[j].sum()), mean=float(means[j])))
    output.mkdir(parents=True)
    pd.DataFrame(results).to_csv(output/"contrasts.csv", index=False)
    pd.DataFrame(map_rows).to_csv(output/"map_effects.csv", index=False)
    (output/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    (output/"design.json").write_text(json.dumps({
        "analysis":"Y1b direct route corpus-stratified reaggregation",
        "post_hoc":True,"source_file":source.name,
        "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_design":design["experiment"],"metrics":list(METRICS),
        "effect":"real_common_mask minus direct_only, identical archived paired query deltas",
        "corpus":"recipient dataset from manifest; original retained queries and 20 maps fixed",
        "bootstrap":"5000 crossed dataset-subject x normalized recipient-reference, independently resample clusters within each corpus, equally weight fixed donor maps, within-map weighted query mean; same procedure as Y1b merge; restart same RNG seed for each corpus",
        "bootstrap_seed":SEED,"bootstrap_reps":B,"ci":"percentile 95%, unadjusted",
        "no_inference":True,"decision":"CI lower > 0; no comparison of cross-corpus difference or equivalence",
        "pooled_replay_verified":True,"numpy":np.__version__,"pandas":pd.__version__
    },indent=2,allow_nan=False)+"\n")
    print(pd.DataFrame(results)[["corpus","metric","mean_pp","ci_low_pp","ci_high_pp","map_query_pairs"]].to_string(index=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source,args.output)
