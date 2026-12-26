# SpikeGPT-EEG2Text

The generator behind the "SpikeGPT" rows. Its code is **not included**: it is unpublished work that we received for the
audit, it has no public repository and no licence, and we do not yet have permission to pass it on.

## Source and versions

| Part | Version | Available |
|---|---|---|
| Backbone code | github.com/ridgerchu/SpikeGPT | public; `bash baselines/setup.sh spikegpt-backbone` |
| Backbone weights | `SpikeGPT-216M.pth`, tokenizer `20B_tokenizer.json` | from the backbone's authors |
| EEG-to-text code | `src/eval.py` SHA-256 `4de2bad6...fd971cbd4`, `src/data/dataset.py` SHA-256 `417155ca...9d28508f` | no |
| Configuration | `configs/run2_film_only.yaml` SHA-256 `277fccbb...b7004e320` | no |
| Trained checkpoint | `best_train-eeg.film.pt`, 905,452,913 bytes, epoch 1 | no |
| Python packages | `requirements-legacy.txt` | yes |

Full hashes are written in `controls/spikegpt/ee_original.py` and `controls/spikegpt/ee_frozen_hashes.json`.

## What is missing

- the model, training, evaluation and data code: `src/models/`, `src/train.py`, `src/eval.py`, `src/data/`
- the configuration (`y2.py` derives its noise configuration from it)
- the checkpoint, and the two noise-trained checkpoints
- the generated sentences, because they contain corpus text

If you have the code, set `SPIKEGPT_ROOT` (folder that contains `src/`) and `SPIKEGPT_CKPT`; our scripts in
`controls/spikegpt/` do the rest.

## Tables

| Table | From stored results | Run again |
|---|---|---|
| T01, SpikeGPT rows | yes, with intervals | no |
| T01, other rows | yes | yes, with data and a GPU |
| T02, noise row | yes | no |
| T06 | yes | no |
| T07 | yes | no |
| T08 | yes | no |
| T29, SpikeGPT rows | yes | not applicable (counts) |
| all other tables | do not use this generator | |

"From stored results" means the scores and per-query counts in `results/C/`; the sentences themselves cannot be scored again
without the missing files.
