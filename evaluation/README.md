# Evaluation

| Script | Input | Tables |
|---|---|---|
| `crossed_bootstrap.py` | per-query numbers in `results/` | T01, T04, T06 |
| `donor_counts.py` | data and donor manifest | TEXT: donors per query, composition of the test set |
| `bart_bootstrap.py` | generated sentences, run in `$EEG2TEXT_WORK/bart_adapter` | none; T01 uses `crossed_bootstrap.py` |
| `braintranslator_bootstrap.py` | generated sentences, run in `$EEG2TEXT_WORK/braintranslator` | T26 |
| `semkey_crossed_bootstrap.py` | output folder of `semkey_followup.py` | T27 |
| `semkey_reaggregate.py` | zip of the output of `y1b.py` | T28 |
| `spikegpt_matched_shuffle_f1.py` | output folder of `ee_continued.py` | T06 |

Only `crossed_bootstrap.py` runs from this repository as it is. The others read generated sentences or per-query files with
corpus text, which are not included.

**Intervals of T01.** Each family uses its own seeds: ten for BART, five for Flan-T5 and BrainTranslator. Participants, sentences and seeds are drawn with replacement, 100,000 draws, `numpy.random.default_rng(0)`,
the same draw for every input. The SpikeGPT-based generator has one checkpoint and therefore no seed axis.
