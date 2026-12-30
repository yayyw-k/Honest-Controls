# Generators

**BART adapter**
- `bart/run_final.sh`: 1 epoch, 5 seeds (T01, T24)
- `substitution/train_later_seeds.py`: 5 more seeds (T01)
- `substitution/run_first_seeds.py`, `run_later_seeds.py`: input replaced at test time (T01), see [PROTOCOL.md](substitution/PROTOCOL.md)
- `bart/train_bart_extended.py`: 10 epochs (T19)
- `bart/y7.py GPU`: 10 epochs with and without injection (T24)

**Flan-T5 adapter**
- `flan_t5/run_schedule.py x3`, then `x3b`, then `y3` (T01, T04, T22, T23). These include the injection runs. `run_schedule.py`
  replaces our original job scripts, which were tied to our server.

**BrainTranslator**
- `braintranslator/run_required_5ep_group.sh`: 5 epochs (T25)
- `braintranslator/run_gpu.sh`: 30 epochs (T01, T26), runs the 10-epoch BART adapter first

**SemKey**
- `semkey/semkey_shuffle.py`, `semkey_followup.py`: one shuffle (T27, T28)
- `semkey/y1.py`, `y1b.py`, `y8.py`: 20 strict shuffles, 20 relaxed shuffles, by sentence length (T28)
- `semkey/r2_word_controls.py`, `r2_epoch_audit.py`: extra checks, not in a table

GPU numbers are hard-coded in places: `run_final.sh` uses GPU 3, and the BrainTranslator scripts take 1, 2 or 3, which also
selects the runs. `semkey_shuffle.py` runs inside the SemKey checkout and has the name of our stage-1 checkpoint in it;
change it if you train your own.
