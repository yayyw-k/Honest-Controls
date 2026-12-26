import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import os, sys, json, hashlib, shutil, datetime
from pathlib import Path

H = _paths.WORK
ROOT = H / "semkey"
DEST = Path(os.environ["Y1_DEST"])
SOURCE = _paths.code('semkey_shuffle.py')
R2 = H / "followup/R2/run"
OLD = ROOT / "audit_pipeline/matched_shuffle_v1"

def sha(p):
    with open(p, "rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()

def write(p, obj):
    Path(p).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
    )

assert not DEST.exists()
reviewed = json.loads(
    _paths.HASHES.read_text()
)
assert sha(SOURCE) == reviewed["semkey"]["sha256"]

DEST.mkdir(parents=True)

write(DEST / "design.json", {
    "experiment": "Y1a archived strict donor maps, v3",
    "created_at": datetime.datetime.now().astimezone().isoformat(),
    "archived_permutations_sha256": sha(OLD / "permutations.npz"),
    "map_rule": "archived donors[0..19], original seeds 312..331, no new maps",
    "post_hoc": True,
    "epoch": 0,
    "eligible": 369,
    "original_seed": 312,
    "additional_seeds": list(range(313, 332)),
    "routes": ["direct_only", "guidance_only"],
    "primary": "MiniLM 4-way real minus shuffle",
    "secondary": ["cosine", "recipient_preference", "recipient_minus_donor_cosine"],
    "bootstrap": 5000,
    "bootstrap_seed": 20261220,
    "bootstrap_unit": "crossed dataset-subject and reference",
    "source_sha256": sha(SOURCE),
    "inference": "original full batches",
    "decision": "positive CI lower > 0; retain all maps"
})

shutil.copy2(__file__, DEST / "y1.py")
shutil.copy2(SOURCE, DEST / "semkey_original.py")

os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

source = SOURCE.read_text()
marker = "OUT=A/'matched_shuffle_v1'; OUT.mkdir(exist_ok=False)"
assert source.count(marker) == 1

source = source.replace(
    marker, f"OUT=Path({str(DEST)!r})"
)

prefix = source.split("def synthetic_guidance(b):")[0]
assert "model=model.to(DEVICE).eval()" in prefix

# Original dataset, donor construction, model initialization
exec(compile(prefix, str(SOURCE), "exec"), globals())

assert ep == 0, ("Unexpected checkpoint epoch", ep)
assert N == 4512 and len(eligible) == 369

saved = np.load(OLD / "permutations.npz", allow_pickle=False)
assert np.array_equal(saved["eligible"], eligible)
assert np.array_equal(saved["official_order"], order)
assert np.array_equal(saved["donors"], np.stack(perms))

hashes = json.loads((R2 / "checkpoint_hashes.json").read_text())
assert hashes["stage2"] == sha(ck)
assert hashes["stage1"] == sha(s1)

candidates = np.load(R2 / "candidates.npz", allow_pickle=False)
old_candidates = np.load(OLD / "candidates.npz", allow_pickle=False)

C4 = candidates["4"]
assert np.array_equal(C4, old_candidates["4"])
assert C4.shape == (369, 4)
assert np.array_equal(C4[:, 0], eligible)

seeds = list(range(312, 332))
maps = saved["donors"].copy()
assert maps.shape == (20, N)
allowed = {}
for g in valid:
    for i in g:
        allowed[i] = sum(ref[i] != ref[j] and rows[i]["text uid"] != rows[j]["text uid"] for j in g)
stats = {
    "eligible": len(eligible),
    "allowed_donor_count_distribution": dict(Counter(allowed.values())),
    "map0_overlap": {str(i): float(np.mean(q[eligible] == maps[0,eligible])) for i,q in enumerate(maps)},
    "unique_assignments": len(np.unique(maps,axis=0)),
    "varying_positions": int(np.any(maps[:,eligible] != maps[0,eligible],axis=0).sum()),
    "pairwise_overlap_matrix": np.mean(maps[:,None,eligible] == maps[None,:,eligible],axis=-1).tolist()
}
write(DEST / "overlap_stats.json", stats)
print("OVERLAP_STATS",json.dumps(stats),flush=True)

np.savez_compressed(
    DEST / "donor_maps.npz",
    seeds=seeds, donors=np.stack(maps), eligible=eligible
)

write(DEST / "map_hashes.json", {
    str(s): hashlib.sha256(q.tobytes()).hexdigest()
    for s, q in zip(seeds, maps)
})

def load_old(mode):
    path = R2 / f"{mode}.csv"
    df = pd.read_csv(path, keep_default_na=False)
    assert df.target.astype(str).tolist() == target
    return df.prediction.astype(str).tolist()

real = load_old("real")

assert all(
    process(real[i]) == process(basepred[i])
    for i in eligible
), "Archived real predictions differ from official baseline"

write(DEST / "baseline_hashes.json", {
    name: sha(R2 / f"{name}.csv")
    for name in ("real", "direct_only", "guidance_only")
})

enc = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cuda:0",
    local_files_only=True
)

def embed(strings):
    return enc.encode(
        strings, batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False
    )

T = embed(target)
P0 = embed([process(real[i]) for i in eligible])

def score(PP, q):
    sims = np.einsum("id,ijd->ij", PP, T[C4])
    tie = np.isclose(
        sims, sims.max(1)[:, None], atol=1e-7, rtol=0
    )

    recipient = np.sum(PP * T[eligible], axis=1)
    donor = np.sum(PP * T[q[eligible]], axis=1)
    delta = recipient - donor

    return {
        "4way": tie[:, 0] / tie.sum(1),
        "cosine": recipient,
        "recipient_minus_donor_cosine": delta,
        "recipient_preference":
            (delta > 1e-7) + .5 * (np.abs(delta) <= 1e-7)
    }

@torch.no_grad()
def infer(route, q):
    predictions = []
    offset = 0

    for bb in tqdm(batches, desc=route):
        items = []

        for i in range(offset, offset + len(bb)):
            t = dict(rows[i])
            d = rows[q[i]]

            if route == "direct_only":
                t["eeg"] = d["eeg"]
                t["mask"] = d["mask"]
            else:
                for k in cols:
                    t[k] = d[k]

            items.append(t)

        b = default_collate(items)
        b = {
            k: v.to(DEVICE) if torch.is_tensor(v) else v
            for k, v in b.items()
        }

        predictions.extend(model.generate(b))
        offset += len(bb)

    assert len(predictions) == N
    return predictions

map_rows = []
query_rows = []
diffs = defaultdict(list)

# Reuse prior results only by exact array identity, not seed label.
cache = {}
reuse = ROOT / "donor20_1220" / "Y1b_merged"
if reuse.is_dir() and (reuse / "COMPLETE.json").is_file():
    d=json.loads((reuse / "design.json").read_text())
    assert d["source_sha256"] == sha(SOURCE)
    assert json.loads((reuse / "baseline_hashes.json").read_text()) == json.loads((DEST / "baseline_hashes.json").read_text())
    z=np.load(reuse / "donor_maps.npz",allow_pickle=False)
    assert np.array_equal(z["eligible"],eligible)
    assert np.array_equal(np.load(reuse/"permutations.npz")["official_order"],order)
    mh=json.loads((reuse/"map_hashes.json").read_text())
    prior=pd.read_csv(reuse/"map_effects.csv")
    for seed0,q0 in zip(z["seeds"],z["donors"]):
        assert mh[str(seed0)]==hashlib.sha256(q0.tobytes()).hexdigest()
        for i,q in enumerate(maps):
            if np.array_equal(q,q0):
                for route in ("direct_only","guidance_only"):
                    path=reuse/f"{route}_seed{seed0}.csv"
                    hit=prior[(prior.seed==seed0)&(prior.route==route)]
                    if path.is_file() and len(hit)==1:
                        if (seeds[i],route) in cache:
                            prev=cache[(seeds[i],route)]
                            assert sha(prev)==sha(path),"Same donor map yielded different predictions"
                        cache[(seeds[i],route)]=path
write(DEST/"reuse_plan.json",{
    f"{seed}_{route}":{"path":str(p),"sha256":sha(p)}
    for (seed,route),p in cache.items() if seed!=312
})
print("REUSE MATCHED",len({seed for seed,route in cache if seed!=312}),"nonbaseline maps",flush=True)

for seed, q in zip(seeds, maps):
    assert shutil.disk_usage(H).free >= 10 * 1024**3

    baseline = score(P0, q)

    for route in ("direct_only", "guidance_only"):
        tag = f"{route}_seed{seed}"
        print("RUNNING", tag, flush=True)

        selected = None

        if seed == 312:
            pred = load_old(route)
            selected = [pred[i] for i in eligible]
            print("REUSED archived map0",tag,flush=True)
        elif (seed,route) in cache:
            path=cache[(seed,route)]
            df=pd.read_csv(path,keep_default_na=False)
            assert df.position.tolist()==list(eligible)
            assert df.target.astype(str).tolist()==[target[i] for i in eligible]
            selected=df.prediction.astype(str).tolist()
            print("REUSED exact archived map",tag,path,flush=True)
        else:
            pred=infer(route,q)
            selected=[pred[i] for i in eligible]

        pd.DataFrame({
            "position": eligible,
            "target": [target[i] for i in eligible],
            "prediction": selected
        }).to_csv(DEST / f"{tag}.csv", index=False)

        PP = embed([process(s) for s in selected])
        result = score(PP, q)

        row = {"seed": seed, "map_index": seed-312, "route": route}

        for metric in baseline:
            delta = baseline[metric] - result[metric]
            row[f"real_{metric}"] = float(baseline[metric].mean())
            row[f"shuffle_{metric}"] = float(result[metric].mean())
            row[f"gap_{metric}"] = float(delta.mean())
            diffs[(route, metric)].append(delta)

            for j, i in enumerate(eligible):
                query_rows.append({
                    "seed": seed,
                    "route": route,
                    "position": int(i),
                    "metric": metric,
                    "delta": float(delta[j])
                })

        map_rows.append(row)

        pd.DataFrame(map_rows).to_csv(
            DEST / "map_effects.csv", index=False
        )

        print("FINISHED", tag, row, flush=True)

pd.DataFrame(query_rows).to_csv(
    DEST / "paired_queries.csv", index=False
)

subjects = [
    str(rows[i]["prompt"][1]) + "|" +
    str(rows[i]["prompt"][2])
    for i in eligible
]

references = [ref[i] for i in eligible]

su, si = np.unique(subjects, return_inverse=True)
re, ri = np.unique(references, return_inverse=True)

rng = np.random.default_rng(20261220)
W = []

while len(W) < 5000:
    w = (
        np.bincount(
            rng.integers(len(su), size=len(su)),
            minlength=len(su)
        )[si]
        *
        np.bincount(
            rng.integers(len(re), size=len(re)),
            minlength=len(re)
        )[ri]
    )

    if w.sum():
        W.append(w / w.sum())

W = np.stack(W)
summary = {}

for (route, metric), values in diffs.items():
    A = np.stack(values)
    assert A.shape == (20, 369)

    map_means = A.mean(1)
    pooled = A.mean(0)
    ci = np.quantile(W @ pooled, [.025, .975])

    summary[f"{route}_{metric}"] = {
        "mean": float(pooled.mean()),
        "ci95": ci.tolist(),
        "map_sd": float(map_means.std(ddof=1)),
        "map_min": float(map_means.min()),
        "map_max": float(map_means.max()),
        "positive_maps": int((map_means > 0).sum()),
        "n_maps": 20
    }

write(DEST / "summary.json", summary)
assert len(map_rows)==40 and len(query_rows)==40*369*4
write(DEST / "COMPLETE.json", {
    "execution_status":"COMPLETE","scientific_validation":"PENDING",
    "experiment":"Y1a","maps":20,"conditions":40,"eligible":369,
    "bootstrap":5000,"reused_conditions":2+sum(seed!=312 for seed,route in cache)
})
(DEST / "COMPLETE").write_text("Y1a execution complete\n")

print(json.dumps(summary, indent=2), flush=True)
print("Y1_COMPLETE", flush=True)
