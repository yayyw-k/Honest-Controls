# Data

No EEG, audio or text of the corpora is included. Check the terms of each source before use.
`W` is the working folder: `W=$(python paths.py WORK)`.

| Data | Source | Get it | Prepare it |
|---|---|---|---|
| ZuCo 1.0 | OSF `q3zws` | `python data/zuco1/download_zuco1.py` | `zuco1/` |
| ZuCo 2.0 | OSF `2urht` | by hand | [zuco2/README.md](zuco2/README.md) |
| Listening EEG | Dryad `doi:10.5061/dryad.070jc` | by hand, into `$W/reading/data/broderick_dryad/` | `listening/broderick_dryad_extract.py` |
| Audiobook and word times | OpenNeuro `ds004408` | `python data/listening/download_openneuro.py ds004408 $W/reading/data/broderick stimuli` | the other files in `listening/` |

## ZuCo 1.0

| Step | Script | Output below `$W` |
|---|---|---|
| word features | `zuco1/extract.py SR` (also `NR`, `TSR`) | `reading/features/` |
| fixation-related potentials | `zuco1/frp_extract.py SR` | `reading/frp/` |
| the same, deconvolved | `zuco1/frp_deconv.py SR` | `reading/frp_deconv/` |
| both, with the 0.5-15 Hz filter applied to the continuous signal | `zuco1/frp_extract_matched.py SR`, `zuco1/frp_deconv_matched.py SR` | `reading/frp_matched/`, `reading/frp_deconv_matched/` |
| sentence split of the BART and Flan-T5 adapters | `zuco1/make_split.py` | `bart_split/zuco_sr_splits.json` |
| arrays of the BART and Flan-T5 adapters | `zuco1/prepare_data_v2.py` | `bart_adapter/data_v2/` |

The eye-channel, sentence and scaling probes use the first pair of potentials, the template probes the `_matched` pair.
`make_split.py` was written afterwards: the program that first made the split was not kept, but this rule gives exactly
the same 280, 60 and 60 sentences.

BrainTranslator uses the pickle made by the EEG-To-Text repository, then `generators/braintranslator/prepare_audit_data.py`.
SemKey uses its own preprocessing.

## Listening EEG

`broderick_extract.py stim`, then `broderick_dryad_extract.py fwd` and `rev`, `extended_acoustic_features.py`,
`prepare_mel_features.py`. The learned decoder also needs `prepare_split.py` and `extract_embeddings.py`, which look in
`$W/listening/data/`; `python -m experiments T10 --rerun` prints the links to make.
