import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import argparse
import csv
import json
import pickle
import random
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from transformers import BartTokenizer, BartForConditionalGeneration
sys.path.insert(0, str(_paths.EEG_TO_TEXT))
from model_decoding_audit import BrainTranslator
from nltk.translate.bleu_score import corpus_bleu

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True,
    choices=["eeg", "eye", "combined", "shuffle", "zero", "noise"])
ap.add_argument("--seed", type=int, required=True)
a = ap.parse_args()

EPOCHS = 5
BATCH = 32

start = time.time()

random.seed(a.seed)
np.random.seed(a.seed)
torch.manual_seed(a.seed)
torch.cuda.manual_seed_all(a.seed)

rng = np.random.default_rng(a.seed)
device = torch.device("cuda:0")

root = _paths.WORK / "braintranslator"
out = root / "results_required_5ep" / f"{a.mode}_seed{a.seed}"
out.mkdir(parents=True, exist_ok=True)

checkpoint = out / "checkpoint.pt"

if (out / "metrics.json").exists():
    print("ALREADY COMPLETE", flush=True)
    raise SystemExit(0)

with open(root / "audit_data.pkl", "rb") as f:
    data = pickle.load(f)

tok = BartTokenizer.from_pretrained("facebook/bart-large")

def common_rows(rows):
    groups = {}

    for r in rows:
        key = (r["subject"], int(np.sum(r["mask"])))
        groups.setdefault(key, set()).add(r["reference"])

    return [
        r for r in rows
        if len(groups[
            (r["subject"], int(np.sum(r["mask"])))
        ]) > 1
    ]

data = {k: common_rows(v) for k, v in data.items()}

texts = {
    k: set(r["reference"] for r in v)
    for k, v in data.items()
}

assert not texts["train"] & texts["dev"]
assert not texts["train"] & texts["test"]
assert not texts["dev"] & texts["test"]

def arrays(rows):
    eeg = np.stack([r["eeg"] for r in rows]).astype("float32")
    eye = np.stack([r["eye"] for r in rows]).astype("float32")
    mask = np.stack([r["mask"] for r in rows]).astype(bool)
    ids = np.stack([r["target_ids"] for r in rows]).astype("int64")
    return eeg, eye, mask, ids

te, ty, tm, _ = arrays(data["train"])

eye_mean = ty[tm].mean(axis=0)
eye_std = np.maximum(ty[tm].std(axis=0), 1e-4)

noise_mean = te[tm].mean(axis=0)
noise_std = te[tm].std(axis=0)

del te, ty, tm

noise_stats = {}

def make_input(rows, split):
    eeg, eye, mask, ids = arrays(rows)

    eye = (eye - eye_mean) / eye_std
    eye[~mask] = 0

    if a.mode == "shuffle":
        groups = {}

        for i, r in enumerate(rows):
            key = (r["subject"], int(mask[i].sum()))
            groups.setdefault(key, []).append(i)

        donors = []

        for i, r in enumerate(rows):
            key = (r["subject"], int(mask[i].sum()))

            pool = [
                j for j in groups[key]
                if rows[j]["reference"] != r["reference"]
            ]

            assert pool

            j = int(rng.choice(pool))
            assert mask[j].sum() == mask[i].sum()
            assert rows[j]["reference"] != r["reference"]
            donors.append(j)

        eeg = eeg[donors]

    elif a.mode == "noise":
        eeg = rng.normal(
            noise_mean,
            noise_std,
            size=eeg.shape
        ).astype("float32")

        noise_stats[split] = {
            "target_mean_feature_variance":
                float(np.mean(noise_std ** 2)),
            "actual_mean_feature_variance":
                float(np.mean(eeg[mask].var(axis=0)))
        }

    elif a.mode in ("eye", "zero"):
        eeg.fill(0)

    if a.mode not in ("eye", "combined"):
        eye.fill(0)

    eeg[~mask] = 0

    if a.mode == "zero":
        mask[:] = True

    x = np.zeros(
        (len(rows), eeg.shape[1], 848),
        dtype=np.float32
    )

    x[:, :, :840] = eeg
    x[:, :, 840:844] = eye

    ids[ids == tok.pad_token_id] = -100

    assert np.isfinite(x).all()
    assert mask.any(axis=1).all()

    return TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(mask),
        torch.from_numpy(ids)
    )

train = make_input(data["train"], "train")
dev = make_input(data["dev"], "dev")
test = make_input(data["test"], "test")

print("MODE:", a.mode, "SEED:", a.seed, flush=True)
print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("SAMPLES:", len(train), len(dev), len(test), flush=True)
print("UNIQUE SENTENCES:",
      {k: len(v) for k, v in texts.items()}, flush=True)

bart = BartForConditionalGeneration.from_pretrained(
    "facebook/bart-large",
    dtype=torch.float32
)

model = BrainTranslator(
    bart,
    in_feature=848
).float().to(device)

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=5e-7,
    momentum=0.9
)

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=30,
    gamma=0.1
)

loader = DataLoader(
    train,
    batch_size=BATCH,
    shuffle=True
)

vloader = DataLoader(
    dev,
    batch_size=BATCH,
    shuffle=False
)

start_epoch = 0
history = []

if checkpoint.exists():
    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False
    )

    assert state["mode"] == a.mode
    assert state["seed"] == a.seed

    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])

    start_epoch = state["epoch"]
    history = state["history"]

    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])

    del state

    print("RESUMING FROM EPOCH", start_epoch, flush=True)

for ep in range(start_epoch, EPOCHS):

    epstart = time.time()

    model.train()
    losses = []

    for step, (x, m, y) in enumerate(loader):

        x = x.to(device)
        m = m.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)

        loss = model(x, m, ~m, y).loss

        assert torch.isfinite(loss), "Non-finite training loss"

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (step + 1) % 20 == 0:
            print(
                "EPOCH", ep + 1,
                "STEP", step + 1, "/", len(loader),
                "LOSS", float(np.mean(losses)),
                "SECONDS", round(time.time()-epstart, 1),
                flush=True
            )

    scheduler.step()

    model.eval()
    vl = []

    with torch.no_grad():
        for x, m, y in vloader:
            x = x.to(device)
            m = m.to(device)
            y = y.to(device)

            loss = model(x, m, ~m, y).loss
            assert torch.isfinite(loss)

            vl.append(loss.item())

    record = {
        "epoch": ep + 1,
        "train_loss": float(np.mean(losses)),
        "dev_loss": float(np.mean(vl)),
        "seconds": time.time() - epstart
    }

    history.append(record)

    print("EPOCH COMPLETE:", record, flush=True)

    tmp = out / "checkpoint.tmp"

    torch.save({
        "mode": a.mode,
        "seed": a.seed,
        "epoch": ep + 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "history": history,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state()
    }, tmp)

    tmp.replace(checkpoint)

    with open(out / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print("CHECKPOINT SAVED", flush=True)

# Teacher forcing OFF.
# No reference labels are passed to generate().

model.eval()
preds = []

print("START TF OFF EVALUATION", flush=True)

with torch.no_grad():
    for step, (x, m, _) in enumerate(
        DataLoader(test, batch_size=16)
    ):
        x = x.to(device)
        m = m.to(device)

        z = model.addin_forward(x, ~m)

        generated = model.pretrained.generate(
            inputs_embeds=z,
            attention_mask=m[:, :z.shape[1]],
            num_beams=5,
            do_sample=False,
            max_length=100
        )

        preds.extend(
            tok.batch_decode(
                generated,
                skip_special_tokens=True
            )
        )

        if (step + 1) % 10 == 0:
            print("EVAL BATCH:", step + 1, flush=True)

refs = [r["reference"] for r in data["test"]]

assert len(preds) == len(refs)

with open(out / "predictions.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["subject", "reference", "prediction"])

    for r, p in zip(data["test"], preds):
        w.writerow([r["subject"], r["reference"], p])

def tokens(s):
    return str(s).lower().split()

def f1(p, r):
    p, r = tokens(p), tokens(r)
    n = sum((Counter(p) & Counter(r)).values())
    return 2*n/max(1, len(p)+len(r))

candidates = sorted(set(refs))

top1, ranks = [], []

for p, r in zip(preds, refs):
    scores = np.array([f1(p,c) for c in candidates])
    correct = scores[candidates.index(r)]

    above = int(np.sum(scores > correct))
    equal = int(np.sum(scores == correct))

    top1.append(1/equal if above == 0 else 0)
    ranks.append(1 + above + (equal-1)/2)

metrics = {
    "mode": a.mode,
    "seed": a.seed,
    "epochs": EPOCHS,
    "test_samples": len(refs),
    "candidates": len(candidates),
    "chance_top1": 1/len(candidates),
    "bleu1": 100*corpus_bleu(
        [[tokens(r)] for r in refs],
        [tokens(p) for p in preds],
        weights=(1,0,0,0)
    ),
    "retrieval_top1": float(np.mean(top1)),
    "mean_rank": float(np.mean(ranks)),
    "teacher_forcing_eval": False,
    "noise_stats": noise_stats,
    "history": history,
    "elapsed_seconds": time.time()-start
}

tmp = out / "metrics.tmp"

with open(tmp, "w") as f:
    json.dump(metrics, f, indent=2)

tmp.replace(out / "metrics.json")

# Keep predictions, metrics and learning history.
# Delete the resume checkpoint only after successful evaluation.

checkpoint.unlink(missing_ok=True)

print(metrics, flush=True)
print("RUN COMPLETE", flush=True)
