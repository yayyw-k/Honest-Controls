# Changes for the release

We changed the original scripts only so that they run from this repository. No formula, seed, threshold, model setting or data
rule was changed. The scripts have not been rerun since.

- Absolute paths now come from `paths.py`.
- SHA-256 constants were updated where a checked script had changed.
- Some comments, docstrings and messages were translated into English.
- Renamed: `r9word.py` to `r9word_original.py`, `EA4_gpu67_1215.py` to `ea4_original.py`, `ea5.py` to `ea5_original.py`,
  `injection.py` to `trf_injection.py`.
- Two text fields in the outputs of `zuco_word_scaling_v2.py` and `reading_followup.py` were shortened.

The code in `baselines/spikegpt_eeg2text/code/` was treated the same way. Its default configuration is now
`configs/run2_film_only.yaml`, and `spikegpt_backbone.py` has a license notice. The configuration hash in `ee_frozen_hashes.json` is
the one from the original run.

`generators/substitution/` and `probes/template/injection_NR_TSR/` were added later. `train_later_seeds.py` is the original training
call without the encoder probe. `y5_task.py` and `y9_task.py` are `y5.py` and `y9.py` with the task and output folder as arguments;
`y5_task.py` skips the reader-specific waveforms, and `y9_task.py` can stop after one condition.
The substitution `PROTOCOL.md` is translated from the original plans.

Written for the release:

- `experiments/`, `paths.py`, `evaluation/crossed_bootstrap.py`, `evaluation/donor_counts.py`, `injection/rms_cosine.py`, `baselines/setup.sh`
- `data/zuco1/make_split.py`: the original split script was lost; this one gives the same split.
- `generators/flan_t5/run_schedule.py`: replaces three job scripts, with the same run order and selection rules. It picks the same
  schedules from the stored pilot results, but has not been used for a full training run.
