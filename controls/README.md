# Controls

| Script | What it does | Tables |
|---|---|---|
| `spikegpt/ee_original.py`, `ee_continued.py` | evaluates one checkpoint on the true EEG, a matched shuffle and noise | T01, T06, T07 |
| `spikegpt/x5.py` | repeats the matched shuffle with 20 donor maps | T01, T06 |
| `spikegpt/decision.py`, `decision_policy.json` | margins fixed before the runs; also used by `probes/word/x4.py` | T01, T03 |
| `spikegpt/y2.py` | trains the generator on noise and evaluates the 2 x 2 design | T07, T08 |
| `decision_rules/y10.py` | false alarms and power of each decision rule, on the simulations of `listening/followup_v5.py R1` | T05, T12 |

The `spikegpt/` scripts use the model code in `baselines/spikegpt_eeg2text/code/` and need weights that are not included:
[baselines/spikegpt_eeg2text/README.md](../baselines/spikegpt_eeg2text/README.md).

**Matched shuffle:** each query receives the EEG of a different sentence from the same participant and task, with the same
number of words and the same mask.
