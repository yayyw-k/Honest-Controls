"""
=============================================================================
Step 2 - SpikeGPT-EEG2Text dataset
-----------------------------------------------------------------------------
Reads the pickles of the ZuCo conversion ({subject: [sentence_obj, ...]}) and builds
EEG-text pairs for SpikeGPT (GPT-NeoX BPE tokenizer).

Design:
  * EEG       : sequence of word-level 840-d features (8 bands x 105), normalized per word.
  * text      : encoded with the GPT-NeoX 20B tokenizer of SpikeGPT 216M.
  * noise mode: for the four-scenario benchmark of Jo et al. (2024). Same sentences,
                only the EEG values are replaced with normal random numbers.
  * split     : 80/10/10 by sentence index, as in Wang & Ji (subjects read the same
                sentences in the same order, so sentences do not cross splits).
=============================================================================
"""
import os
import pickle
from typing import List, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# The GPT-NeoX tokenizer uses Tokenizer from the huggingface 'tokenizers' library
from tokenizers import Tokenizer

# 8 frequency bands (theta1,theta2,alpha1,alpha2,beta1,beta2,gamma1,gamma2)
BANDS = ["_t1", "_t2", "_a1", "_a2", "_b1", "_b2", "_g1", "_g2"]
EEG_DIM = 105 * len(BANDS)  # = 840

# GPT-NeoX 20B tokenizer: <|endoftext|> = id 0, used for both pad and eos.
PAD_ID = 0
EOS_ID = 0


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def normalize_1d(t: torch.Tensor) -> torch.Tensor:
    """Normalize a 1d tensor to mean 0 / SD 1 (global z-score, as in Wang & Ji)."""
    mean = t.mean()
    std = t.std()
    return (t - mean) / (std + 1e-8)


def normalize_per_band(t: torch.Tensor, n_band: int = len(BANDS)) -> torch.Tensor:
    """Z-score within each band: the 8 bands (105 channels each) are normalized separately.

    A global z-score suppresses some bands, because the scale differs between bands. In a probe,
    word-level decodability was higher with per_band (0.521 -> 0.534). The MTE sees a sequence
    of words, so this normalization fits better.
    """
    x = t.view(n_band, -1)
    x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-8)
    return x.reshape(-1)


def get_word_eeg(word_obj: dict, eeg_type: str = "GD",
                 bands: List[str] = BANDS,
                 norm: str = "global") -> Optional[torch.Tensor]:
    """8-band EEG features of one word as an 840-d tensor. None if defective.

    Returns None for:
      - a missing band key (happens in ZuCo 2.0)
      - a wrong dimension
      - NaN values
    """
    feats = []
    try:
        for b in bands:
            feats.append(word_obj["word_level_EEG"][eeg_type][eeg_type + b])
    except (KeyError, TypeError):
        return None

    vec = np.concatenate(feats)
    if len(vec) != EEG_DIM:
        return None

    t = torch.from_numpy(vec).float()
    if torch.isnan(t).any():
        return None
    return normalize_per_band(t) if norm == "per_band" else normalize_1d(t)


def load_tokenizer(tokenizer_path: str) -> Tokenizer:
    """Load the GPT-NeoX 20B BPE tokenizer of SpikeGPT."""
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(
            f"tokenizer not found: {tokenizer_path}\n"
            f"  -> check the path external/SpikeGPT/20B_tokenizer.json")
    return Tokenizer.from_file(tokenizer_path)


def load_pickles(pickle_dir: str, task_files: List[str]) -> List[dict]:
    """Load the given pickle files into a list of dicts."""
    dicts = []
    for fname in task_files:
        path = os.path.join(pickle_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"pickle not found: {path}\n"
                f"  -> see the data step in the README of this folder")
        with open(path, "rb") as f:
            dicts.append(pickle.load(f))
        print(f"[INFO] loaded: {fname}")
    return dicts


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
class EEGTextDataset(Dataset):
    """Pairs of an EEG feature sequence and text tokens.

    Args:
        pickle_dicts : result of load_pickles() (one {subject: [sent,...]} per task)
        phase        : 'train' | 'dev' | 'test'
        tokenizer    : GPT-NeoX Tokenizer
        eeg_mode     : 'eeg'   = real EEG features
                       'noise' = replaced with normal random numbers (baseline of Jo et al.)
        max_eeg_len  : maximum length of the EEG (word) sequence; longer ones are cut, shorter ones zero-padded
        max_text_len : maximum number of text tokens
    """

    def __init__(self,
                 pickle_dicts: List[dict],
                 phase: str,
                 tokenizer: Tokenizer,
                 eeg_mode: str = "eeg",
                 max_eeg_len: int = 56,
                 max_text_len: int = 56,
                 eeg_type: str = "GD",
                 bands: List[str] = BANDS,
                 split=(0.8, 0.1, 0.1),
                 noise_seed: int = 312,
                 eeg_norm: str = "global"):
        assert phase in ("train", "dev", "test")
        assert eeg_mode in ("eeg", "noise")
        assert eeg_norm in ("global", "per_band")
        self.phase = phase
        self.tokenizer = tokenizer
        self.eeg_mode = eeg_mode
        self.max_eeg_len = max_eeg_len
        self.max_text_len = max_text_len
        self.eeg_type = eeg_type
        self.bands = bands
        self.eeg_norm = eeg_norm

        # separate generator, so that noise mode is reproducible
        self._gen = torch.Generator().manual_seed(noise_seed)

        self.samples: List[dict] = []
        n_skip = 0

        for d in pickle_dicts:
            subjects = list(d.keys())
            total = len(d[subjects[0]])  # every subject has the same number of sentences
            tr = int(split[0] * total)
            dv = tr + int(split[1] * total)
            phase_range = {
                "train": range(0, tr),
                "dev": range(tr, dv),
                "test": range(dv, total),
            }[phase]

            for subj in subjects:
                for i in phase_range:
                    sample = self._build_sample(d[subj][i])
                    if sample is not None:
                        self.samples.append(sample)
                    else:
                        n_skip += 1

        print(f"[INFO] EEGTextDataset(phase={phase}, eeg_mode={eeg_mode}): "
              f"{len(self.samples)} samples ({n_skip} excluded)")
        if len(self.samples) == 0:
            raise RuntimeError("No samples. Check the path and content of the pickles.")

    # -------------------------------------------------------------------------
    def _build_sample(self, sent_obj: Optional[dict]) -> Optional[dict]:
        """One sentence -> sample dict. None for a defective sentence."""
        if sent_obj is None:
            return None

        text = sent_obj.get("content", None)
        words = sent_obj.get("word", None)
        if not text or not words:
            return None

        # fix known errors in the ZuCo text (see Wang & Ji)
        text = text.replace("emp11111ty", "empty").replace("film.1", "film.")

        # --- EEG: 840-d features of each word ---
        word_feats = []
        for w in words:
            feat = get_word_eeg(w, self.eeg_type, self.bands, norm=self.eeg_norm)
            if feat is None:
                return None  # one defective word excludes the sentence
            word_feats.append(feat)

        if len(word_feats) == 0:
            return None

        # cut to max_eeg_len
        word_feats = word_feats[:self.max_eeg_len]
        eeg_len = len(word_feats)
        eeg = torch.stack(word_feats)  # (eeg_len, 840)

        # zero-pad to (max_eeg_len, 840)
        if eeg_len < self.max_eeg_len:
            pad = torch.zeros(self.max_eeg_len - eeg_len, EEG_DIM)
            eeg = torch.cat([eeg, pad], dim=0)

        # EEG mask (1 = word, 0 = padding)
        eeg_mask = torch.zeros(self.max_eeg_len)
        eeg_mask[:eeg_len] = 1.0

        # --- text: GPT-NeoX BPE ---
        ids = self.tokenizer.encode(text).ids
        ids = ids[:self.max_text_len - 1]      # leave room for EOS
        ids = ids + [EOS_ID]                   # end-of-sentence token
        text_len = len(ids)
        if text_len < self.max_text_len:
            ids = ids + [PAD_ID] * (self.max_text_len - text_len)
        input_ids = torch.tensor(ids, dtype=torch.long)

        # text mask (1 = real token + EOS, 0 = padding), used in the loss
        text_mask = torch.zeros(self.max_text_len)
        text_mask[:text_len] = 1.0

        return {
            "eeg": eeg,                 # (max_eeg_len, 840)
            "eeg_mask": eeg_mask,       # (max_eeg_len,)
            "eeg_len": eeg_len,         # int
            "input_ids": input_ids,     # (max_text_len,)
            "text_mask": text_mask,     # (max_text_len,)
            "text": text,               # original text (for evaluation)
        }

    # -------------------------------------------------------------------------
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        eeg = s["eeg"]

        # noise mode: same sentence and length, only the EEG values become normal random numbers
        # (Jo et al. 2024, for a fair comparison of EEG and random input)
        if self.eeg_mode == "noise":
            eeg = torch.randn(eeg.shape, generator=self._gen)
            eeg = eeg * s["eeg_mask"].unsqueeze(-1)  # padding stays 0

        return {
            "eeg": eeg,
            "eeg_mask": s["eeg_mask"],
            "eeg_len": s["eeg_len"],
            "input_ids": s["input_ids"],
            "text_mask": s["text_mask"],
            "text": s["text"],
        }


# -----------------------------------------------------------------------------
# collate / DataLoader
# -----------------------------------------------------------------------------
def collate_fn(batch: List[dict]) -> dict:
    """List of sample dicts -> batch dict. Tensors are stacked, texts stay a list."""
    return {
        "eeg": torch.stack([b["eeg"] for b in batch]),               # (B, L_eeg, 840)
        "eeg_mask": torch.stack([b["eeg_mask"] for b in batch]),     # (B, L_eeg)
        "eeg_len": torch.tensor([b["eeg_len"] for b in batch]),      # (B,)
        "input_ids": torch.stack([b["input_ids"] for b in batch]),   # (B, L_text)
        "text_mask": torch.stack([b["text_mask"] for b in batch]),   # (B, L_text)
        "text": [b["text"] for b in batch],                          # list[str]
    }


def build_dataloaders(cfg: dict, tokenizer: Tokenizer,
                       eeg_mode: str = "eeg"):
    """Build the train/dev/test DataLoaders from the config.

    Args:
        cfg       : dict loaded from the config file
        tokenizer : GPT-NeoX Tokenizer
        eeg_mode  : 'eeg' | 'noise'
    """
    # task name -> pickle file
    task_pickle = {
        "SR_v1": "task1-SR-dataset.pickle",
        "NR_v1": "task2-NR-dataset.pickle",
        "NR_v2": "task2-NR-2.0-dataset.pickle",
        "TSR_v1": "task3-TSR-dataset.pickle",
    }
    pickle_dir = os.path.join(cfg["data"]["zuco_root"], "pickle")
    files = [task_pickle[t] for t in cfg["data"]["task_combo"]]
    dicts = load_pickles(pickle_dir, files)

    common = dict(
        tokenizer=tokenizer,
        eeg_mode=eeg_mode,
        max_eeg_len=cfg["data"]["max_eeg_len"],
        max_text_len=cfg["data"]["max_text_len"],
        split=tuple(cfg["data"]["split"]),
        noise_seed=cfg["project"]["seed"],
        eeg_norm=cfg["data"].get("eeg_norm", "global"),
    )
    loaders = {}
    for phase in ("train", "dev", "test"):
        ds = EEGTextDataset(dicts, phase, **common)
        loaders[phase] = DataLoader(
            ds,
            batch_size=cfg["train"]["batch_size"],
            shuffle=(phase == "train"),
            collate_fn=collate_fn,
            num_workers=4,
            pin_memory=True,
        )
    return loaders


# -----------------------------------------------------------------------------
# Quick check when run directly
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="EEGTextDataset check")
    parser.add_argument("--config", default="configs/run2_film_only.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    tok = load_tokenizer(cfg["model"]["spikegpt"]["tokenizer"])
    print(f"[INFO] vocab size = {tok.get_vocab_size()}")

    loaders = build_dataloaders(cfg, tok, eeg_mode="eeg")
    batch = next(iter(loaders["train"]))
    print("\n[batch check]")
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k:12s}: {tuple(v.shape)}  {v.dtype}")
        else:
            print(f"  {k:12s}: list[{len(v)}]  e.g. {v[0][:50]!r}")
