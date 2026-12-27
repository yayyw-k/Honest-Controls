# Probes

| Folder | Script | What it does | Tables |
|---|---|---|---|
| `word/` | `r9word_original.py` | ridge probe for word codes | T03, T13, T18 |
| | `x4.py` | the same with an MLP, 3 seeds | T03, T13, T14 |
| | `y4.py` | codes that only a nonlinear probe can read (gate for the MLP) | T14 |
| | `y6.py` | MLP with participant identity | T03, T14 |
| | `y11.py` | ridge and MLP on ZuCo 2.0 | T03, T14, T18 |
| `template/` | `master5_artifact_controls.py` | template retrieval, shared code | T16, T17 |
| | `eb_partial.py SR`, `eb_partial_calrefs_v2.py NR` | shuffle floor | T16, T17 |
| | `x1.py` | TSR, top-1 only | T03, T17 |
| | `y5.py` | injected waveform, SR | T03, T15, T17 |
| | `y9.py` | labels shuffled before deconvolution | T03, T15, T16, T17 |
| | `injection_NR_TSR/run.sh` | the injections of `y5.py` and `y9.py` for TSR and NR | T03, T15, T17 |
| `sentence/` | `matched_information_budget.py`, `..._extended.py`, `reading_followup.py R11` | sentence probe on the generators' inputs | T19 |
| | `reading_followup.py R12`, `R13` | random channel sets, template bits | T30, T16 |
| `scaling/` | `zuco_word_scaling_v2.py`, `r6_followup.py` | retrieval against the amount of training data | T20 |
| `ocular/` | `frp_probes.py`, `probes.py` | probes with the eye channels removed or alone | T30 |

Things to know before a new run:

- The word probes read the injection designs of `injection/bart/EA_followup_1214_gpu67.py` and `ea4_original.py`; run those first.
- `eb_partial.py`, `eb_partial_calrefs_v2.py`, `x1.py` and `y5.py` check the SHA-256 of `reading/results/master4_reading.json`,
  the output of `master5_artifact_controls.py reading`. A fresh output has another hash; compare it and update the constant.
- The floor of the raw TSR template could not be obtained (T16 shows a dash).
- The waveform tests of NR and TSR were added post hoc, with rules fixed before the runs ([protocol](template/injection_NR_TSR/PROTOCOL.md)). Raw NR was not tested.
- `injection_NR_TSR/run.sh` first replays SR and stops if the outputs of `y5.py` and `y9.py` are not reproduced.
