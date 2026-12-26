import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import os
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
from sentence_transformers import SentenceTransformer

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1

ROOT = _paths.WORK / "listening"
OUT = ROOT / "embeddings"
OUT.mkdir(exist_ok=True)

device = "cuda:0"
print("GPU:", torch.cuda.get_device_name(0), flush=True)

manifest = json.loads(
    (ROOT / "results/split_manifest.json").read_text()
)

audio_id = "facebook/wav2vec2-base"
text_id = "sentence-transformers/all-MiniLM-L6-v2"

print("LOADING AUDIO MODEL", flush=True)

processor = Wav2Vec2FeatureExtractor.from_pretrained(audio_id)
model = Wav2Vec2Model.from_pretrained(audio_id).to(device).eval()

print("LOADING TEXT MODEL", flush=True)
text_model = SentenceTransformer(text_id, device=device)

metadata = []

for row in manifest["alignment"]:
    r = row["run"]
    n = row["segments_3s"]

    fs, x = wavfile.read(
        ROOT / f"data/stimuli/audio{r:02d}.wav"
    )

    dtype = x.dtype
    x = x.astype(np.float32)

    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        x /= max(abs(info.min), info.max)

    if x.ndim == 2:
        x = x.mean(axis=1)

    g = math.gcd(fs, 16000)

    x = resample_poly(
        x, 16000 // g, fs // g
    ).astype(np.float32)

    assert len(x) >= n * 48000

    clips = x[:n * 48000].reshape(n, 48000)

    features = []

    with torch.inference_mode():
        for start in range(0, n, 16):
            inputs = processor(
                clips[start:start+16],
                sampling_rate=16000,
                return_tensors="pt",
                padding=True
            )

            inputs = {
                k: v.to(device)
                for k, v in inputs.items()
            }

            h = model(**inputs).last_hidden_state
            h = h.mean(dim=1)

            features.append(
                h.cpu().numpy().astype(np.float32)
            )

    audio_emb = np.concatenate(features)

    with np.load(
        ROOT / f"data/bro_feat_fwd/stim_run-{r:02d}.npz"
    ) as d:
        on = d["w_on"]
        off = d["w_off"]
        words = d["word"]

    texts = []

    for i in range(n):
        a, b = i * 3, (i + 1) * 3

        idx = np.where(
            (on < b) & (off > a)
        )[0]

        text = " ".join(
            str(words[j]) for j in idx
        ).strip()

        texts.append(text)

    valid = np.array([bool(t) for t in texts])

    text_emb = text_model.encode(
        texts,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    ).astype(np.float32)

    assert audio_emb.shape == (n, 768)
    assert text_emb.shape == (n, 384)
    assert np.isfinite(audio_emb).all()
    assert np.isfinite(text_emb).all()

    dst = OUT / f"run-{r:02d}.npz"

    np.savez_compressed(
        dst,
        audio=audio_emb,
        text=text_emb,
        transcripts=np.array(texts),
        text_valid=valid,
        segment_start=np.arange(n)*3,
        segment_end=(np.arange(n)+1)*3
    )

    metadata.append({
        "run": r,
        "segments": n,
        "valid_text_segments": int(valid.sum()),
        "audio_shape": list(audio_emb.shape),
        "text_shape": list(text_emb.shape)
    })

    print(
        f"RUN {r:02d} COMPLETE",
        "audio:", audio_emb.shape,
        "text:", text_emb.shape,
        "valid text:", int(valid.sum()),
        flush=True
    )

with open(OUT / "metadata.json", "w") as f:
    json.dump({
        "audio_model": audio_id,
        "text_model": text_id,
        "audio_revision": getattr(model.config, "_commit_hash", None),
        "audio_pooling": "mean last hidden state",
        "segment_seconds": 3,
        "text_definition": "words overlapping each 3-second interval",
        "runs": metadata
    }, f, indent=2)

print("ALL EMBEDDINGS COMPLETE", flush=True)
