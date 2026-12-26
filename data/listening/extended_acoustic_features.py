import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import re
import json
import numpy as np
from pathlib import Path
from scipy.io import wavfile
from scipy.signal import (
    butter, sosfiltfilt, hilbert, resample_poly
)
from math import gcd

ROOT = _paths.WORK/'reading'
SRC = ROOT / "data/broderick/stimuli"
OUT = ROOT / "bro_feat_extended"
OUT.mkdir(exist_ok=True)

FS = 100

VOWELS = set(
    "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split()
)

FEATURES = {
    "vowel": VOWELS,
    "voiced": VOWELS | set("B D G V DH Z ZH JH M N NG L R W Y".split()),
    "stop": set("P B T D K G".split()),
    "fricative": set("F V TH DH S Z SH ZH HH".split()),
    "affricate": set("CH JH".split()),
    "nasal": set("M N NG".split()),
    "approximant": set("L R W Y".split()),
    "labial": set("P B M F V W".split()),
    "coronal": set("T D S Z N L R TH DH SH ZH CH JH".split()),
    "dorsal": set("K G NG Y W".split()),
    "high_vowel": set("IY IH UW UH".split()),
    "mid_vowel": set("EH EY AH ER AO OW".split()),
    "low_vowel": set("AA AE".split()),
    "front_vowel": set("IY IH EH EY AE".split()),
    "back_vowel": set("AA AO OW UH UW".split()),
    "rounded_vowel": set("AO OW UH UW OY".split()),
    "diphthong": set("AW AY EY OW OY".split())
}

KNOWN = set().union(*FEATURES.values())
SIL = {"", "SIL", "SP", "SPN", "<UNK>"}

def read_tier(path, name):
    t = path.read_text(encoding="utf-8")

    blocks = re.split(r"(?m)^\s*item \[\d+\]:", t)

    for block in blocks:
        if re.search(
            rf'name\s*=\s*"{name}"', block
        ):
            rows = re.findall(
                r'xmin\s*=\s*([\d.eE+-]+)\s+'
                r'xmax\s*=\s*([\d.eE+-]+)\s+'
                r'text\s*=\s*"([^"]*)"',
                block
            )

            return [
                (float(a), float(b), c.strip())
                for a, b, c in rows
                if c.strip().upper() not in SIL
            ]

    raise ValueError(f"Missing tier {name}: {path}")

def acoustic(x, fs, T, edges):
    g = gcd(fs, FS)
    cols = []

    for lo, hi in zip(edges[:-1], edges[1:]):
        sos = butter(
            4, [lo, hi],
            btype="bandpass",
            fs=fs,
            output="sos"
        )

        y = sosfiltfilt(sos, x)
        e = np.abs(hilbert(y)) ** 0.6

        e = sosfiltfilt(
            butter(4, 8, fs=fs, output="sos"),
            e
        )

        e = resample_poly(e, FS//g, fs//g)
        cols.append(np.clip(e[:T], 0, None))

    bands = np.stack(cols, axis=1)
    broadband = bands.mean(axis=1)

    onset = np.maximum(
        np.diff(broadband, prepend=broadband[0]),
        0
    )

    return np.column_stack([bands, onset])

def annotations(phones, words, T, dur, reverse):
    X = np.zeros(
        (T, 2 + len(FEATURES)),
        dtype=np.float32
    )

    def index(a, b):
        t = dur - b if reverse else a
        return int(round(t * FS))

    for a, b, label in phones:
        p = re.sub(r"\d", "", label.upper())

        if p not in KNOWN:
            raise ValueError(f"Unknown phoneme: {label}")

        i = index(a, b)

        if 0 <= i < T:
            X[i, 0] = 1

            for j, members in enumerate(FEATURES.values()):
                if p in members:
                    X[i, 2+j] = 1

    for a, b, word in words:
        i = index(a, b)

        if 0 <= i < T:
            X[i, 1] = 1

    return X

for run in range(1, 21):
    fs, x = wavfile.read(
        SRC / f"audio{run:02d}.wav"
    )

    x = x.astype(np.float64)

    if x.ndim > 1:
        x = x.mean(axis=1)

    dur = len(x) / fs

    phones = read_tier(
        SRC / f"audio{run:02d}.TextGrid",
        "phones"
    )

    words = read_tier(
        SRC / f"audio{run:02d}.TextGrid",
        "words"
    )

    edges = np.geomspace(
        80, min(8000, fs*0.45), 17
    )

    for cond in ["fwd", "rev"]:
        st = np.load(
            ROOT / f"bro_feat_{cond}/stim_run-{run:02d}.npz"
        )

        T = len(st["env"])

        y = x if cond == "fwd" else x[::-1].copy()

        A = acoustic(y, fs, T, edges)

        L = annotations(
            phones, words, T, dur,
            reverse=(cond == "rev")
        )

        X = np.column_stack([A, L]).astype(np.float32)

        assert len(X) == T
        assert np.isfinite(X).all()

        names = (
            [f"band_{i+1}" for i in range(16)]
            + ["acoustic_onset", "phoneme_onset",
               "word_onset"]
            + list(FEATURES)
        )

        assert X.shape[1] == len(names)

        np.savez_compressed(
            OUT / f"{cond}_run-{run:02d}.npz",
            X=X,
            names=np.array(names),
            band_edges=edges,
            fs=FS
        )

        print(
            cond, run,
            "shape=", X.shape,
            "phones=", len(phones),
            "words=", len(words),
            flush=True
        )

with open(OUT / "feature_definition.json", "w") as f:
    json.dump({
        "sampling_rate": FS,
        "bands": 16,
        "band_spacing": "logarithmic",
        "phonetic_features": {
            k: sorted(v) for k,v in FEATURES.items()
        },
        "reverse_annotations":
            "forward interval offsets mapped to reversed time"
    }, f, indent=2)

print("ALL EXTENDED FEATURES COMPLETE")
