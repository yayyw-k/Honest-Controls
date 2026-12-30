# SpikeGPT-EEG2Text

The generator behind the "SpikeGPT" rows. The code in `code/` was written by another author and is included with their permission
([THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)). We only translated comments and messages, and left out configurations and
tools that the paper does not use. LoRA is imported but switched off.

## Setup

1. `bash baselines/setup.sh spikegpt-backbone` clones SpikeGPT into `code/external/SpikeGPT`.
2. Put `SpikeGPT-216M.pth` and `20B_tokenizer.json` from the SpikeGPT authors in that folder.
3. Convert ZuCo with EEG-To-Text (`bash baselines/setup.sh eeg-to-text`) and put `task1-SR-dataset.pickle`, `task2-NR-dataset.pickle` and
   `task2-NR-2.0-dataset.pickle` in `code/data/zuco/pickle/`.
4. Install `requirements-legacy.txt`. `SPIKEGPT_ROOT` and `SPIKEGPT_CKPT` change the default locations (see `paths.py`).

```bash
python -m src.train --config configs/run2_film_only.yaml --eeg-mode eeg   # train on EEG, from code/
python controls/spikegpt/y2.py train OUT SEED                             # train on noise, from the repository root
```

We have not rerun these from this repository, and a new model may differ from ours.

## Not included

The checkpoints (the EEG-trained model `best_train-eeg.film.pt`, epoch 1, and two noise-trained models), the ZuCo data and the
generated sentences. `ee_continued.py`, `x5.py` and `y2.py eval` compare with the archived outputs of the original run and stop
without them. T06-T08 and the SpikeGPT rows of the other tables can still be rebuilt from `results/C/`.

## Hashes of the original files

SHA-256 before translation:

```
4de2bad660ad72ac290e1f851ab98eba83eb0f1e162d53447e5a8c5fd971cbd4  src/eval.py
417155ca2fdcddae734eb2e2a1457a3607237cb0884899a3cd04bb6d9d28508f  src/data/dataset.py
c70b85b6ab3806b0cde0c1ee85598d6f2828b386b0caf36db6f73c1796dd5fda  src/train.py
277fccbbf2d0f59a70b224a3b7a969a99251de73083de13a5788040b7004e320  configs/run2_film_only.yaml
```
