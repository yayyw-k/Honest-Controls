# Evaluation

`crossed_bootstrap.py` computes the intervals of T01, T04 (row without a code) and T06 (top-1) from `results/`. Participants, sentences and
seeds are resampled (100,000 draws). There is only one SpikeGPT checkpoint, so its intervals have no seed axis.

The other scripts need generated sentences or data that are not included:

- `donor_counts.py`: donors per query
- `bart_bootstrap.py`: BART intervals, not used in the tables
- `braintranslator_bootstrap.py`: T26
- `semkey_crossed_bootstrap.py`: T27, `semkey_reaggregate.py`: T28
- `spikegpt_matched_shuffle_f1.py`: T06
