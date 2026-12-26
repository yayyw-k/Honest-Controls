import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import json
from pathlib import Path
import numpy as np
from scipy.io import wavfile

ROOT = _paths.WORK / "listening"
SRC = ROOT / "data/bro_feat_fwd"

SEED = 20261205
rng = np.random.default_rng(SEED)

subjects = sorted({
    p.name.split("_")[0]
    for p in SRC.glob("sub-*_run-*.npz")
})

assert len(subjects) == 19

subjects = rng.permutation(subjects).tolist()
runs = rng.permutation(np.arange(1, 21)).tolist()

split = {
    "seed": SEED,
    "train": {
        "subjects": sorted(subjects[:13]),
        "runs": sorted(runs[:14])
    },
    "val": {
        "subjects": sorted(subjects[13:16]),
        "runs": sorted(runs[14:17])
    },
    "test": {
        "subjects": sorted(subjects[16:]),
        "runs": sorted(runs[17:])
    }
}

for key in ["subjects", "runs"]:
    for a, b in [
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ]:
        assert not (
            set(split[a][key]) &
            set(split[b][key])
        )

print("===== DATA SPLIT =====")
print(json.dumps(split, indent=2))

alignment = []

for r in range(1, 21):
    fs, audio = wavfile.read(
        ROOT / f"data/stimuli/audio{r:02d}.wav",
        mmap=True
    )

    with np.load(SRC / f"stim_run-{r:02d}.npz") as d:
        stim_len = len(d["env"])

    lengths = []
    offsets = []
    ratios = []

    for s in subjects:
        with np.load(SRC / f"{s}_run-{r:02d}.npz") as d:
            eeg = d["eeg"]

            assert eeg.shape[0] == 128
            assert np.isfinite(eeg).all()

            lengths.append(eeg.shape[1])
            offsets.append(int(d["offset"]))
            ratios.append(float(d["align_ratio"]))

    audio_len = int(len(audio) / fs * 100)
    common_len = min(
        min(lengths),
        stim_len,
        audio_len
    )

    row = {
        "run": r,
        "audio_seconds": len(audio) / fs,
        "stim_seconds": stim_len / 100,
        "min_eeg_seconds": min(lengths) / 100,
        "max_eeg_seconds": max(lengths) / 100,
        "common_samples": common_len,
        "segments_3s": common_len // 300,
        "offsets": sorted(set(offsets)),
        "alignment_ratios": sorted(set(ratios))
    }

    alignment.append(row)

    print(
        f"Run {r:02d}",
        "audio:", round(row["audio_seconds"], 2),
        "EEG:", round(row["min_eeg_seconds"], 2),
        "-", round(row["max_eeg_seconds"], 2),
        "segments:", row["segments_3s"],
        "offsets:", row["offsets"],
        "ratios:", row["alignment_ratios"],
        flush=True
    )

split["alignment"] = alignment
split["sampling_rate"] = 100
split["segment_samples"] = 300

for k in ["train", "val", "test"]:
    n = sum(
        a["segments_3s"]
        for a in alignment
        if a["run"] in split[k]["runs"]
    )

    print(
        k,
        "unique segments:", n,
        "EEG samples:", n * len(split[k]["subjects"])
    )

out = ROOT / "results/split_manifest.json"

with open(out, "w") as f:
    json.dump(split, f, indent=2)

print("SAVED:", out)
print("SPLIT AND DATA CHECK COMPLETE")
