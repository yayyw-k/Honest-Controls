# Data

We do not include any EEG, audio or corpus text. Please check the terms of each source.

| Data | Source | How to get it |
|---|---|---|
| ZuCo 1.0 | OSF `q3zws` | `python data/zuco1/download_zuco1.py` |
| ZuCo 2.0 | OSF `2urht` | by hand, see [zuco2/README.md](zuco2/README.md) |
| Listening EEG | Dryad `doi:10.5061/dryad.070jc` | by hand, into `$W/reading/data/broderick_dryad/` |
| Audiobook, word times | OpenNeuro `ds004408` | `python data/listening/download_openneuro.py ds004408 $W/reading/data/broderick stimuli` |

`W` is the working folder: `W=$(python paths.py WORK)`.

## ZuCo 1.0

```bash
python data/zuco1/extract.py SR               # word features; also NR, TSR
python data/zuco1/frp_extract.py SR           # fixation-related potentials
python data/zuco1/frp_deconv.py SR            # deconvolved
python data/zuco1/frp_extract_matched.py SR   # both again, with the 0.5-15 Hz filter on the continuous signal
python data/zuco1/frp_deconv_matched.py SR
python data/zuco1/make_split.py               # split for BART and Flan-T5
python data/zuco1/prepare_data_v2.py          # arrays for BART and Flan-T5
```

The template probes use the `_matched` potentials; the eye-channel, sentence and scaling probes use the other pair.
The original split script was lost; `make_split.py` gives the same 280/60/60 sentences.

BrainTranslator uses the pickle from the EEG-To-Text repository, followed by `generators/braintranslator/prepare_audit_data.py`.
SemKey has its own preprocessing.

## Listening EEG

In `data/listening/`: `broderick_extract.py stim`, `broderick_dryad_extract.py fwd` and `rev`, `extended_acoustic_features.py`,
`prepare_mel_features.py`. The learned decoder also needs `prepare_split.py` and `extract_embeddings.py`, which read from
`$W/listening/data/`; `python -m experiments T10 --rerun` prints the links to make.
