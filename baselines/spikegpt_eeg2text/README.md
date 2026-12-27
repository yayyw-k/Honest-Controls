# SpikeGPT-EEG2Text

The generator behind the "SpikeGPT" rows. Its code in `code/` is the work of another author and is included with that author's
permission. Terms: [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

## What is included

| File in `code/` | Content |
|---|---|
| `src/models/` | EEG encoder, FiLM conditioning, SpikeGPT backbone in plain PyTorch, LoRA (imported, switched off) |
| `src/data/dataset.py` | EEG-text pairs, 80/10/10 split, noise input |
| `src/train.py`, `src/eval.py` | training, decoding and metrics |
| `configs/run2_film_only.yaml` | configuration of the audited model and of the noise-trained models |

Comments and messages were translated; the code is the same as in the original files. SHA-256 of the originals:

| Original file | SHA-256 |
|---|---|
| `src/eval.py` | `4de2bad660ad72ac290e1f851ab98eba83eb0f1e162d53447e5a8c5fd971cbd4` |
| `src/data/dataset.py` | `417155ca2fdcddae734eb2e2a1457a3607237cb0884899a3cd04bb6d9d28508f` |
| `src/train.py` | `c70b85b6ab3806b0cde0c1ee85598d6f2828b386b0caf36db6f73c1796dd5fda` |
| `configs/run2_film_only.yaml` | `277fccbbf2d0f59a70b224a3b7a969a99251de73083de13a5788040b7004e320` |

## What is not included

- **The checkpoints**: the EEG-trained model (`best_train-eeg.film.pt`, 905,452,913 bytes, epoch 1) and the two noise-trained models.
- **Data**: EEG and sentences of ZuCo.
- **Generated sentences**, because they contain corpus text. `ee_continued.py`, `x5.py` and `y2.py eval` check the archived
  outputs of the original run, so they stop without them.
- The author's other configurations and tools, which the tables do not use.

## Set up

1. `bash baselines/setup.sh spikegpt-backbone` clones SpikeGPT and links it as `code/external/SpikeGPT`.
2. Put `SpikeGPT-216M.pth` and `20B_tokenizer.json`, both from the backbone's authors, in that folder.
3. Convert ZuCo with the EEG-To-Text repository (`bash baselines/setup.sh eeg-to-text`) and put `task1-SR-dataset.pickle`,
   `task2-NR-dataset.pickle` and `task2-NR-2.0-dataset.pickle` in `code/data/zuco/pickle/`.
4. Install `requirements-legacy.txt`. To use another folder, set `SPIKEGPT_ROOT` and `SPIKEGPT_CKPT` (see `paths.py`).

Train on EEG, from `code/`: `python -m src.train --config configs/run2_film_only.yaml --eeg-mode eeg`.
Train on noise, from the repository: `python controls/spikegpt/y2.py train OUT SEED`.
A new model will not necessarily equal the audited one. These commands were not run again from this repository.

## Tables

| Table | From stored results | Run again |
|---|---|---|
| T01, SpikeGPT rows; T06; T07 | yes | only with the checkpoint and the archived outputs |
| T08 | yes | the noise training can be run; the evaluation needs the checkpoint and the archived outputs |
| T02, noise row | yes | as T01 |
| T29, SpikeGPT rows | yes | not applicable (counts) |
| all other tables | do not use this generator | |

"From stored results" means the scores and per-query counts in `results/C/`.
