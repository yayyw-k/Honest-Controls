import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import pickle
import json
import numpy as np
from pathlib import Path
from collections import Counter

ROOT = _paths.WORK / "bart_adapter"
SRC = _paths.WORK / "reading/features"
SPLIT = _paths.WORK / "bart_split/zuco_sr_splits.json"

splits = json.loads(SPLIT.read_text())
lookup = {}

for phase in ["train", "val", "test"]:
    for text in splits[phase]:
        assert text not in lookup
        lookup[text] = phase

records = {k: [] for k in splits}
stats = Counter()

for path in sorted(SRC.glob("SR_*.pkl")):
    subject = path.stem.replace("SR_", "")

    with open(path, "rb") as f:
        sentences = pickle.load(f)

    for sent in sentences:
        if not isinstance(sent, dict):
            stats["invalid_sentence"] += 1
            continue

        text = sent.get("text")
        words = sent.get("words")

        if text not in lookup or not words:
            stats["unmatched_or_empty"] += 1
            continue

        eeg_rows, eye_rows, masks = [], [], []

        for w in words:
            eeg = np.asarray(
                w["eeg"], dtype=np.float32
            )

            if eeg.shape == () and np.isnan(eeg):
                eeg = np.full((3, 8, 105), np.nan,
                              dtype=np.float32)
                stats["scalar_missing_eeg"] += 1

            if eeg.shape == () and np.isnan(eeg):
                eeg = np.full((3, 8, 105), np.nan,
                              dtype=np.float32)
                stats["scalar_missing_eeg"] += 1

            if eeg.shape != (3, 8, 105):
                raise ValueError(
                    f"Unexpected EEG shape: {eeg.shape}"
                )

            eeg = eeg.reshape(-1)
            eeg[~np.isfinite(eeg)] = np.nan

            eye = np.array(
                [w[k] for k in
                 ["nfix", "FFD", "GD", "TRT"]],
                dtype=np.float32
            )

            eye[~np.isfinite(eye)] = np.nan

            observed = np.isfinite(eeg).any()

            eeg_rows.append(eeg)
            eye_rows.append(eye)
            masks.append(observed)

            stats["total_words"] += 1
            stats["missing_words"] += int(not observed)

        records[lookup[text]].append({
            "subject": subject,
            "text": text,
            "eeg": np.stack(eeg_rows),
            "eye": np.stack(eye_rows),
            "observed": np.array(masks, dtype=bool),
            "length": len(eeg_rows)
        })

    print("Processed:", subject, flush=True)

print("\n=== DATA SUMMARY V2 ===")

for phase, samples in records.items():
    assert samples

    print(
        phase,
        "samples:", len(samples),
        "unique sentences:", len({s["text"] for s in samples}),
        "subjects:", len({s["subject"] for s in samples})
    )

    groups = {}

    for s in samples:
        key = (s["subject"], s["length"])
        groups.setdefault(key, set()).add(s["text"])

    eligible = sum(
        len(groups[(s["subject"], s["length"])]) > 1
        for s in samples
    )

    print("Shuffle eligible:", eligible, "/", len(samples))

    with open(ROOT / "data_v2" / f"{phase}.pkl", "xb") as f:
        pickle.dump(samples, f)

print("\nStatistics:", dict(stats))
print("DATA V2 COMPLETE")
