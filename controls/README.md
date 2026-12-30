# Controls

In the matched shuffle, each query gets the EEG of a different sentence from the same participant and task, with the same
number of words and the same mask.

- `spikegpt/ee_original.py`, `ee_continued.py`: one checkpoint on EEG, matched shuffle and noise (T01, T06, T07)
- `spikegpt/x5.py`: 20 shuffles (T01, T06)
- `spikegpt/y2.py`: generator trained on noise (T07, T08)
- `spikegpt/decision.py`, `decision_policy.json`: margins, fixed before the runs (T01, T03)
- `decision_rules/y10.py`: false alarms and power of the decision rules (T05, T12). Uses the simulations of `listening/followup_v5.py R1`.

The SpikeGPT scripts need checkpoints that are not included, see [baselines/spikegpt_eeg2text](../baselines/spikegpt_eeg2text/README.md).
