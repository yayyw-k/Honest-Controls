# Generators

| Folder | Script | What it does | Tables |
|---|---|---|---|
| `bart/` | `run_final.sh`, `train_bart_final.py` | BART adapter, 1 epoch, 5 seeds, 8 inputs | T01, T24 |
| | `train_bart_extended.py` | the same, 10 epochs | T19 |
| | `y7.py GPU` | 10 epochs with and without injection, 5 seeds | T24 |
| `flan_t5/` | `run_schedule.py x3`, `x3b`, `y3` | Flan-T5 adapter: schedule, 3 seeds, 2 more seeds | T01, T04, T22, T23 |
| `braintranslator/` | `run_required_5ep_group.sh`, `run_gpu.sh` | BrainTranslator, 5 and 30 epochs | T01, T25, T26 |
| `substitution/` | `train_later_seeds.py` | BART adapter, five more seeds, 5 inputs | T01 |
| | `run_later_seeds.py`, `run_first_seeds.py` | models trained on EEG, input replaced at test time ([protocol](substitution/PROTOCOL.md)) | T01 |
| `semkey/` | `semkey_shuffle.py`, `semkey_followup.py` | SemKey with one matched donor map | T27, T28 |
| | `y1.py`, `y1b.py`, `y8.py` | 20 strict maps, 20 relaxed maps, by sentence length | T28 |
| | `r2_word_controls.py`, `r2_epoch_audit.py` | optional word intervals, training history | not in a table |

Things to know before a new run:

- `flan_t5/x3.py`, `x3b.py` and `y3.py` hold the training of the runs **with and without** injection. `run_schedule.py` is
  new: it replaces the original controllers, keeps their order and selection rules, and drops their waiting for a free GPU,
  locks and packing.
- `bart/run_final.sh` uses GPU 3; `braintranslator/*.sh` take a GPU number (1, 2 or 3) that also selects their share of the runs.
  `run_gpu.sh` runs the 10-epoch BART adapter first.
- `semkey_shuffle.py` runs inside the SemKey checkout and expects its trained checkpoints below `audit_pipeline/`, with the
  file name of our stage-1 checkpoint written in the script. Train with the SemKey repository's `run_script/`; a new
  checkpoint needs its name entered there.
