import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import pickle
import sys
sys.path.insert(0, str(_paths.EEG_TO_TEXT))
import numpy as np
from pathlib import Path
from collections import Counter
from transformers import BartTokenizer
from data import get_input_sample

home = _paths.WORK

with open(home / "datasets/ZuCo/task1-SR/pickle/task1-SR-dataset.pickle", "rb") as f:
    raw = pickle.load(f)

tok = BartTokenizer.from_pretrained("facebook/bart-large")

rows = {"train": [], "dev": [], "test": []}
stats = Counter()

def norm(s):
    return " ".join(str(s).split())

for subj, sentences in raw.items():
    path = home / f"reading/features/SR_{subj}.pkl"

    with path.open("rb") as f:
        feat = pickle.load(f)

    lookup = {}

    for t in feat:
        lookup.setdefault(norm(t["text"]), []).append(t)

    for i, s in enumerate(sentences):
        stats["total"] += 1

        if s is None:
            stats["missing"] += 1
            continue

        sample = get_input_sample(s, tok)

        if sample is None:
            stats["author_rejected"] += 1
            continue

        matches = lookup.get(norm(s["content"]), [])

        if len(matches) != 1:
            stats["sentence_match_failed"] += 1
            continue

        words = matches[0]["words"]

        fixed = [
            w for w in words
            if np.isfinite(w["nfix"]) and w["nfix"] > 0
        ]

        pw = [norm(w["content"]) for w in s["word"]]
        fw = [norm(w["w"]) for w in fixed]

        if pw != fw:
            stats["word_match_failed"] += 1
            continue

        et = np.array([
            [w["nfix"], w["FFD"], w["GD"], w["TRT"]]
            for w in fixed
        ], dtype=np.float32)

        if not np.isfinite(et).all():
            stats["invalid_et"] += 1
            continue

        eeg = sample["input_embeddings"].numpy().astype(np.float32)
        mask = sample["input_attn_mask"].numpy()

        if not np.isfinite(eeg).all():
            stats["invalid_eeg"] += 1
            continue

        if len(et) != int(mask.sum()) or len(et) > 56:
            stats["length_mismatch"] += 1
            continue

        padded_et = np.zeros((56, 4), dtype=np.float32)
        padded_et[:len(et)] = et

        phase = "train" if i < 320 else "dev" if i < 360 else "test"

        rows[phase].append({
            "subject": subj,
            "reference": s["content"],
            "eeg": eeg,
            "eye": padded_et,
            "mask": mask,
            "target_ids": sample["target_ids"].numpy()
        })

        stats["accepted"] += 1

    print("COMPLETE:", subj, dict(stats), flush=True)

texts = {
    k: set(norm(r["reference"]) for r in v)
    for k, v in rows.items()
}

for a,b in [("train","dev"),("train","test"),("dev","test")]:
    assert not texts[a] & texts[b], (a,b)

for k,v in rows.items():
    print(k, "samples:", len(v),
          "sentences:", len(texts[k]))

print("FINAL STATS:", dict(stats))

assert all(rows.values())

out = home / "braintranslator/audit_data.pkl"

with out.open("wb") as f:
    pickle.dump(rows, f)

print("SAVED:", out)
print("DATA PREPARATION COMPLETE")
