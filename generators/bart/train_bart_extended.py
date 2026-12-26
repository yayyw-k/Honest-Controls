import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import argparse
import json
import pickle
import random
import csv
import re
import math
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BartForConditionalGeneration, BartTokenizerFast

ROOT = _paths.WORK / "bart_adapter"

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=[
    "eeg", "eye", "combined", "shuffle",
    "zero", "noise", "mask", "zero_length"
])
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--tag", default="pilot")
args = ap.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

assert torch.cuda.is_available()
device = "cuda"

data = {}
for phase in ["train", "val", "test"]:
    with open(ROOT / "data_v2" / f"{phase}.pkl", "rb") as f:
        data[phase] = pickle.load(f)

# Require different sentences of equal length
# from the same subject and same split.
rng = np.random.default_rng(args.seed)
donors = {}

for phase, rows in data.items():
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["subject"], r["length"])].append(i)

    eligible = []
    mapping = {}

    for i, r in enumerate(rows):
        candidates = [
            j for j in groups[(r["subject"], r["length"])]
            if rows[j]["text"] != r["text"]
        ]
        if candidates:
            eligible.append(i)
            mapping[i] = int(rng.choice(candidates))

    donors[phase] = (eligible, mapping)
    print(phase, "matched samples:", len(eligible), flush=True)

# Fit normalization using training data only.
def fit_stats(key, dim):
    total = np.zeros(dim, dtype=np.float64)
    squared = np.zeros(dim, dtype=np.float64)
    count = np.zeros(dim, dtype=np.float64)

    for r in data["train"]:
        x = r[key].astype(np.float64)
        valid = np.isfinite(x)
        x = np.where(valid, x, 0)
        total += x.sum(axis=0)
        squared += (x*x).sum(axis=0)
        count += valid.sum(axis=0)

    count = np.maximum(count, 1)
    mean = total / count
    var = squared / count - mean**2
    std = np.sqrt(np.maximum(var, 1e-8))

    return mean.astype(np.float32), std.astype(np.float32)

em, es = fit_stats("eeg", 2520)
gm, gs = fit_stats("eye", 4)

def normalize(x, mean, std):
    z = (x - mean) / std
    return np.where(np.isfinite(z), z, 0).astype(np.float32)


# Estimate noise moments from observed training EEG.
total = np.zeros(2520, dtype=np.float64)
sq = np.zeros(2520, dtype=np.float64)
count = np.zeros(2520, dtype=np.float64)

for r in data["train"]:
    valid = np.isfinite(r["eeg"])
    z = normalize(r["eeg"], em, es).astype(np.float64)
    total += z.sum(axis=0)
    sq += (z*z).sum(axis=0)
    count += valid.sum(axis=0)

count = np.maximum(count, 1)
noise_mean = total / count
noise_std = np.sqrt(
    np.maximum(sq/count - noise_mean**2, 0)
)

print("Noise statistics:",
      "mean =", float(noise_mean.mean()),
      "std =", float(noise_std.mean()),
      flush=True)

# Fixed padded input size across conditions.
SLOTS = max(r["length"] for rows in data.values() for r in rows)
DIM = 2524

class AuditDataset(Dataset):
    def __init__(self, phase):
        self.phase = phase
        self.rows = data[phase]
        self.ids, self.mapping = donors[phase]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        i = self.ids[idx]
        r = self.rows[i]

        eeg = normalize(r["eeg"], em, es)
        eye = normalize(r["eye"], gm, gs)

        n = r["length"]
        x = np.zeros((SLOTS, DIM), dtype=np.float32)
        mask = np.zeros(SLOTS, dtype=np.int64)
        mask[:n] = 1

        mode = args.mode

        if mode == "shuffle":
            donor = self.rows[self.mapping[i]]
            assert donor["text"] != r["text"]
            assert donor["length"] == n
            assert donor["subject"] == r["subject"]
            eeg = normalize(donor["eeg"], em, es)
            x[:n, :2520] = eeg

        elif mode == "eeg":
            x[:n, :2520] = eeg

        elif mode == "eye":
            x[:n, 2520:] = eye

        elif mode == "combined":
            x[:n, :2520] = eeg
            x[:n, 2520:] = eye

        elif mode == "noise":
            phase_seed = {"train": 0, "val": 1, "test": 2}[self.phase]
            local_rng = np.random.default_rng(
                args.seed + i*1009 + phase_seed*1000003
            )
            noise = local_rng.normal(
                loc=noise_mean,
                scale=noise_std,
                size=eeg.shape
            )
            noise = np.where(np.isfinite(r["eeg"]), noise, 0)
            x[:n, :2520] = noise

        elif mode == "mask":
            x[:n, 0] = r["observed"].astype(np.float32)

        elif mode == "zero":
            # Constant input: no sentence-length information.
            mask[:] = 1

        elif mode == "zero_length":
            pass

        return (
            torch.from_numpy(x),
            torch.from_numpy(mask),
            r["text"],
            r["subject"]
        )

noise_stats = {}
if args.mode == "noise":
    for phase in ("train", "val", "test"):
        ds = AuditDataset(phase)
        sums = np.zeros(2520); squares = np.zeros(2520); counts = np.zeros(2520)
        for j, i in enumerate(ds.ids):
            x, _, _, _ = ds[j]
            valid = np.isfinite(ds.rows[i]["eeg"])
            z = x.numpy()[:len(valid), :2520].astype(np.float64)
            sums += z.sum(axis=0); squares += (z*z).sum(axis=0); counts += valid.sum(axis=0)
        keep = counts > 0
        mean = sums[keep]/counts[keep]
        noise_stats[phase] = {"target_mean_feature_variance": float(np.mean(noise_std[keep]**2)), "actual_mean_feature_variance": float(np.mean(np.maximum(squares[keep]/counts[keep]-mean**2,0)))}

tok = BartTokenizerFast.from_pretrained("facebook/bart-base")

class AuditModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bart = BartForConditionalGeneration.from_pretrained(
            "facebook/bart-base"
        )
        self.projection = nn.Linear(DIM, self.bart.config.d_model)

    def forward(self, x, mask, labels):
        return self.bart(
            inputs_embeds=self.projection(x),
            attention_mask=mask,
            labels=labels
        ).loss

    def generate(self, x, mask):
        encoder_outputs = self.bart.get_encoder()(
            inputs_embeds=self.projection(x),
            attention_mask=mask,
            return_dict=True
        )
        return self.bart.generate(
            encoder_outputs=encoder_outputs,
            attention_mask=mask,
            max_new_tokens=96,
            num_beams=1,
            do_sample=False
        )

model = AuditModel().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

def loader(phase):
    return DataLoader(
        AuditDataset(phase),
        batch_size=args.batch_size,
        shuffle=(phase == "train"),
        num_workers=0
    )

out = ROOT / "results" / args.tag / f"{args.mode}_seed{args.seed}"
out.mkdir(parents=True, exist_ok=False)

history = []
best_state = None
best_loss = float("inf")
best_epoch = 0

for ep in range(1, args.epochs+1):
    model.train()
    losses = []

    for step, (x, mask, texts, subjects) in enumerate(loader("train")):
        x, mask = x.to(device), mask.to(device)

        labels = tok(
            list(texts), padding=True,
            return_tensors="pt"
        ).input_ids.to(device)

        labels[labels == tok.pad_token_id] = -100

        opt.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, mask, labels)

        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        losses.append(loss.item())

        if step % 25 == 0:
            print("epoch", ep, "step", step,
                  "loss", loss.item(), flush=True)

    model.eval()
    val_losses = []

    with torch.inference_mode():
        for x, mask, texts, subjects in loader("val"):
            labels = tok(
                list(texts), padding=True,
                return_tensors="pt"
            ).input_ids.to(device)

            labels[labels == tok.pad_token_id] = -100

            loss = model(x.to(device), mask.to(device), labels)
            val_losses.append(loss.item())

    row = {
        "epoch": ep,
        "train_loss": float(np.mean(losses)),
        "val_loss": float(np.mean(val_losses))
    }

    history.append(row)
    print(row, flush=True)
    current = float(row["val_loss"])
    if not math.isfinite(current):
        raise RuntimeError("Nonfinite validation loss")
    if current < best_loss:
        best_loss = current
        best_epoch = ep
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    with open(out / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("BEST EPOCH", best_epoch, "BEST LOSS", best_loss, flush=True)
    if ep >= 5 and ep - best_epoch >= 3:
        print("EARLY STOP", ep, flush=True)
        break

assert best_state is not None
model.load_state_dict(best_state)
del best_state

# Free generation: no target tokens passed to decoder.
model.eval()
preds, refs, subjects_all = [], [], []

with torch.inference_mode():
    for x, mask, texts, subjects in loader("test"):
        gen = model.generate(x.to(device), mask.to(device))
        preds.extend(tok.batch_decode(gen, skip_special_tokens=True))
        refs.extend(texts)
        subjects_all.extend(subjects)

def words(s):
    return s.lower().split()

def f1(a, b):
    a, b = words(a), words(b)
    overlap = sum((Counter(a) & Counter(b)).values())
    return 2*overlap / max(1, len(a)+len(b))

matched = sum(
    sum((Counter(words(p)) & Counter(words(r))).values())
    for p, r in zip(preds, refs)
)

hlen = sum(len(words(p)) for p in preds)
rlen = sum(len(words(r)) for r in refs)

bleu1 = (
    100 * matched / max(1, hlen)
    * min(1, math.exp(1-rlen/max(1, hlen)))
)

candidates = sorted(set(refs))
ranks, top1 = [], []

for pred, ref in zip(preds, refs):
    scores = np.array([f1(pred, c) for c in candidates])
    target = scores[candidates.index(ref)]
    better = int(np.sum(scores > target))
    tied = int(np.sum(scores == target))
    ranks.append(1 + better + (tied-1)/2)
    top1.append(1/tied if better == 0 else 0)

metrics = {
    "mode": args.mode,
    "seed": args.seed,
    "epochs": len(history),
    "max_epochs": args.epochs,
    "best_epoch": best_epoch,
    "best_val_loss": best_loss,
    "noise_stats": noise_stats,
    "teacher_forcing_eval": False,
    "bleu1": bleu1,
    "token_f1": float(np.mean([
        f1(p, r) for p, r in zip(preds, refs)
    ])),
    "retrieval_top1": float(np.mean(top1)),
    "retrieval_mean_rank": float(np.mean(ranks)),
    "retrieval_candidates": len(candidates),
    "test_samples": len(refs),
    "history": history
}

with open(out / "predictions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["subject", "reference", "prediction", "rank"])
    w.writerows(zip(subjects_all, refs, preds, ranks))

(out / "metrics.tmp").write_text(json.dumps(metrics, indent=2))
(out / "metrics.tmp").replace(out / "metrics.json")
print("RESULT", json.dumps(metrics), flush=True)
