import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import json
import numpy as np
from pathlib import Path
from scipy.io import wavfile
from scipy.signal import stft

ROOT = _paths.WORK/'reading'
SRC = ROOT / "data/broderick/stimuli"
OLD = ROOT / "bro_feat_extended"
OUT = ROOT / "bro_feat_mel"
OUT.mkdir(exist_ok=True)

FS = 100

def hz_to_mel(x):
    return 2595 * np.log10(1 + x / 700)

def mel_to_hz(x):
    return 700 * (10**(x / 2595) - 1)

def mel_features(x, fs, T):
    hop = int(round(fs / FS))
    win = int(round(fs * 0.025))
    nfft = 2 ** int(np.ceil(np.log2(win)))

    f, t, Z = stft(
        x,
        fs=fs,
        window="hann",
        nperseg=win,
        noverlap=win-hop,
        nfft=nfft,
        boundary="zeros",
        padded=True
    )

    power = np.abs(Z)**2

    edges = mel_to_hz(
        np.linspace(
            hz_to_mel(80),
            hz_to_mel(min(8000, fs*0.45)),
            18
        )
    )

    bank = np.zeros((16, len(f)))

    for i in range(16):
        a, b, c = edges[i:i+3]
        bank[i] = np.maximum(
            0,
            np.minimum(
                (f-a)/(b-a),
                (c-f)/(c-b)
            )
        )

    mel = np.log1p(bank @ power)
    times = np.arange(T) / FS

    M = np.column_stack([
        np.interp(times, t, row)
        for row in mel
    ])

    edge = np.maximum(
        np.diff(M, axis=0, prepend=M[:1]),
        0
    ).mean(axis=1)

    return M, edge

for run in range(1, 21):
    fs, x = wavfile.read(
        SRC / f"audio{run:02d}.wav"
    )

    original_dtype = x.dtype
    x = x.astype(np.float64)

    if np.issubdtype(original_dtype, np.integer):
        x /= max(abs(np.iinfo(original_dtype).min),
                 np.iinfo(original_dtype).max)

    if x.ndim == 2:
        x = x.mean(axis=1)

    for cond in ["fwd", "rev"]:
        dst = OUT / f"{cond}_run-{run:02d}.npz"

        with np.load(
            OLD / f"{cond}_run-{run:02d}.npz"
        ) as d:
            old = d["X"]
            names = d["names"].tolist()

        y = x if cond == "fwd" else x[::-1].copy()

        M, edge = mel_features(y, fs, len(old))

        X = np.column_stack([
            M,
            edge,
            old[:, 16:]
        ]).astype(np.float32)

        new_names = (
            [f"mel_{i+1}" for i in range(16)]
            + ["spectral_edge"]
            + names[16:]
        )

        assert X.shape == (len(old), 37)
        assert np.isfinite(X).all()

        np.savez_compressed(
            dst,
            X=X,
            names=np.array(new_names),
            fs=FS
        )

        print(
            cond, run,
            "shape:", X.shape,
            "finite:", np.isfinite(X).all(),
            flush=True
        )

with open(OUT / "feature_definition.json", "w") as f:
    json.dump({
        "mel_bands": 16,
        "window_ms": 25,
        "hop_ms": 10,
        "frequency_range_hz": [80, 8000],
        "features": new_names,
        "sampling_rate": FS
    }, f, indent=2)

print("ALL MEL FEATURES COMPLETE")
