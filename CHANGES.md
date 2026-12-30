# Changes to the copied scripts

The scripts were copied from the working folders of the study and changed only so that they run from this repository:

1. **Locations.** Absolute and home-relative paths became `paths.py` names. One line at the top of a script makes `paths.py` importable.
2. **Pinned hashes.** Some scripts check the SHA-256 of another script before they use it. Where that script changed, the constant was updated; the check itself is the same.
3. **Names.** Four files have the name that their importers use: `r9word.py` is `r9word_original.py`, `EA4_gpu67_1215.py` is `ea4_original.py`, `ea5.py` is `ea5_original.py`, `injection.py` is `trf_injection.py`.
4. **Wording.** In `zuco_word_scaling_v2.py` a reference to a person was removed from a docstring and from one text field of the output. Three strings were translated into English: a help text and an error message in `probes/ocular/probes.py`, and a note that `generators/semkey/y8.py` writes to its design file.
5. **Comments.** In 11 files comments and docstrings were translated into English, and the paths in their usage lines were updated. Apart from the strings in item 4, the code of these files is identical before and after, token by token. These lines are not counted in the table; two hash constants (in `reviewed_hashes.json` and `probes/template/y9.py`) follow the new files.

In `probes/sentence/reading_followup.py` one sentence was removed from a text field of the output.

No formula, seed, threshold, model setting or data rule was changed. The changed copies compile, but the experiments were not run again with them.

66 of 78 files changed: 249 lines added, 173 removed, 33 hash constants updated.

| File | Lines added | Lines removed | Hash constants updated |
|---|---|---|---|
| `controls/decision_rules/y10.py` | 2 | 1 |  |
| `controls/spikegpt/ee_continued.py` | 6 | 5 |  |
| `controls/spikegpt/ee_original.py` | 5 | 4 |  |
| `controls/spikegpt/x5.py` | 4 | 3 |  |
| `controls/spikegpt/y2.py` | 4 | 3 |  |
| `data/listening/broderick_dryad_extract.py` | 2 | 1 |  |
| `data/listening/broderick_extract.py` | 2 | 1 |  |
| `data/listening/extended_acoustic_features.py` | 2 | 1 |  |
| `data/listening/extract_embeddings.py` | 2 | 1 |  |
| `data/listening/prepare_mel_features.py` | 2 | 1 |  |
| `data/listening/prepare_split.py` | 2 | 1 |  |
| `data/zuco1/download_zuco1.py` | 2 | 1 |  |
| `data/zuco1/extract.py` | 2 | 1 |  |
| `data/zuco1/frp_deconv.py` | 2 | 1 |  |
| `data/zuco1/frp_deconv_matched.py` | 2 | 1 |  |
| `data/zuco1/frp_extract.py` | 2 | 1 |  |
| `data/zuco1/frp_extract_matched.py` | 2 | 1 |  |
| `data/zuco1/prepare_data_v2.py` | 4 | 3 |  |
| `generators/bart/run_final.sh` | 5 | 1 |  |
| `generators/bart/train_bart_extended.py` | 2 | 1 |  |
| `generators/bart/train_bart_final.py` | 2 | 1 |  |
| `generators/bart/y7.py` | 5 | 4 | 2 |
| `generators/braintranslator/prepare_audit_data.py` | 6 | 3 |  |
| `generators/braintranslator/run_extended_30ep.py` | 3 | 1 |  |
| `generators/braintranslator/run_gpu.sh` | 10 | 8 |  |
| `generators/braintranslator/run_required_5ep.py` | 3 | 1 |  |
| `generators/braintranslator/run_required_5ep_group.sh` | 4 | 1 |  |
| `generators/flan_t5/x3.py` | 5 | 4 | 2 |
| `generators/flan_t5/x3b.py` | 5 | 4 | 2 |
| `generators/flan_t5/y3.py` | 6 | 5 | 2 |
| `generators/semkey/r2_epoch_audit.py` | 2 | 1 |  |
| `generators/semkey/semkey_followup.py` | 5 | 4 |  |
| `generators/semkey/y1.py` | 6 | 5 |  |
| `generators/semkey/y1b.py` | 5 | 4 |  |
| `generators/semkey/y8.py` | 7 | 6 |  |
| `injection/bart/EA3_fixed_gpu67_1215.py` | 3 | 2 | 2 |
| `injection/bart/EA_followup_1214_gpu67.py` | 4 | 3 | 2 |
| `injection/bart/EA_full_1214.py` | 4 | 3 | 1 |
| `injection/bart/EA_pilot_1pct_maskaware_v2.py` | 6 | 5 |  |
| `injection/bart/ea4_original.py` | 3 | 2 | 2 |
| `injection/bart/ea5_original.py` | 3 | 2 | 2 |
| `injection/bart/x2.py` | 5 | 4 | 2 |
| `listening/audio.py` | 4 | 3 |  |
| `listening/final_audit.py` | 1 | 1 |  |
| `listening/followup_v5.py` | 4 | 3 |  |
| `listening/learned_followup.py` | 4 | 3 |  |
| `listening/matched_real_eeg_audit.py` | 4 | 3 |  |
| `listening/remaining.py` | 1 | 1 |  |
| `probes/ocular/frp_probes.py` | 2 | 1 |  |
| `probes/ocular/probes.py` | 2 | 1 |  |
| `probes/scaling/r6_followup.py` | 3 | 2 |  |
| `probes/scaling/zuco_word_scaling_v2.py` | 4 | 3 |  |
| `probes/sentence/matched_information_budget.py` | 6 | 4 |  |
| `probes/sentence/matched_information_budget_extended.py` | 6 | 4 |  |
| `probes/sentence/reading_followup.py` | 4 | 3 |  |
| `probes/template/eb_partial.py` | 3 | 2 | 1 |
| `probes/template/eb_partial_calrefs_v2.py` | 3 | 2 | 1 |
| `probes/template/master5_artifact_controls.py` | 1 | 1 |  |
| `probes/template/x1.py` | 5 | 4 | 1 |
| `probes/template/y5.py` | 5 | 4 | 1 |
| `probes/template/y9.py` | 5 | 4 | 2 |
| `probes/word/r9word_original.py` | 3 | 2 | 1 |
| `probes/word/x4.py` | 5 | 3 | 2 |
| `probes/word/y11.py` | 8 | 7 | 1 |
| `probes/word/y4.py` | 3 | 2 | 2 |
| `probes/word/y6.py` | 5 | 4 | 2 |

Unchanged: `controls/spikegpt/decision.py`, `controls/spikegpt/decision_policy.json`, `data/listening/download_openneuro.py`, `evaluation/bart_bootstrap.py`, `evaluation/braintranslator_bootstrap.py`, `evaluation/semkey_crossed_bootstrap.py`, `evaluation/semkey_reaggregate.py`, `evaluation/spikegpt_matched_shuffle_f1.py`, `generators/semkey/r2_word_controls.py`, `generators/semkey/semkey_shuffle.py`, `listening/prepare_language.py`, `listening/trf_injection.py`, `controls/spikegpt/ee_frozen_hashes.json`.

## `baselines/spikegpt_eeg2text/code/`

The parts of the SpikeGPT-EEG2Text code that T01 and T06-T08 use: model, data, training, evaluation and one configuration.
Comments, docstrings and messages were translated into English, the default configuration name became `configs/run2_film_only.yaml`,
and `spikegpt_backbone.py` got a licence notice. The code is otherwise identical token by token, and the configuration has the same
values. The two hash constants in `controls/spikegpt/ee_original.py` and `ee_continued.py` follow the translated files. The
hash of the configuration in `ee_frozen_hashes.json` is a record of the original run and was not changed. These files are not
counted in the table, and the experiments were not run again with them.

## New files

- `paths.py`, `reviewed_hashes.json`, `listening/matched_source.sha256`, `probes/scaling/scaling_source.sha256`: locations and current hashes
- `experiments/`: one function per table, reading `results/`
- `evaluation/crossed_bootstrap.py`: the intervals of T01, T04 and T06
- `injection/rms_cosine.py`: T31
- `evaluation/donor_counts.py`: donors per test query and the composition of the test set, written for the numbers in the text
- `data/zuco1/make_split.py`: the split rule, recovered afterwards; it gives exactly the stored split
- `generators/flan_t5/run_schedule.py`: replaces three controllers; order, pilot grid and selection rules are the same. On the stored pilot results it selects the stored schedules.
- `baselines/setup.sh`, `baselines/patches/`: third-party code
- `LICENSE`, `THIRD_PARTY_NOTICES.md`

## `generators/substitution/`

Five more BART seeds and the tests with the input replaced at test time, added after the scripts above had been copied. `run_first_seeds.py` and
`run_later_seeds.py` differ from the files that were run only in locations, file names in messages and pinned hashes. `train_later_seeds.py` is the
training call of the original script without the encoder probe that followed it. `PROTOCOL.md` is an English translation of the original plans.
The experiments were not run again from this repository. These files are not counted in the table.

With them, T01 changed from five to ten BART seeds and gained the rows for inputs replaced at test time and for the SpikeGPT-based generator
retrained on noise. The marks of T02 and the units in T29 follow the final version of the paper.

## `injection_NR_TSR/`

Injection tests for NR and TSR, run after the scripts above had been copied. `y5_task.py` and `y9_task.py` are `y5.py` and `y9.py` with the reading
task and the output folder as arguments; `y5_task.py` skips the reader-specific waveforms, and `y9_task.py` can stop after one condition for the replay check.
`compare.py` and `run.sh` are new. As for the other scripts, only locations and pinned hashes differ from the files that were run.
The tests were not run again from this repository. These files are not counted in the table.
