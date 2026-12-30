# Honest Controls for EEG-to-Text Decoding

Beomjun Kim¹\*, Yewon Kim¹\*, Hoonki Lee², Sangyeob Kim¹†

¹ Yonsei University, ² Agency for Defense Development. \* Equal contribution. † Corresponding author.

Code and results for the paper.

This repository asks what the score gap between EEG and a control input measures.
It contains matched controls for reading and listening EEG, probes that are checked
with injected signals, and audits of four EEG-to-text generators and SemKey.

## Rebuild the tables

No data, GPU or extra package is needed; the numbers are computed from the stored results in `results/`.

```bash
python -m experiments T05             # one table
python -m experiments all             # all 31 tables, compared cell by cell with the reported values
python -m experiments text            # numbers that the paper gives only in its text
python -m experiments T05 --verbose   # every cell with its unrounded value and source file
python -m experiments T05 --rerun     # commands of the underlying experiments (printed, not started)
```

Two further checks need only NumPy:

```bash
python -m evaluation.crossed_bootstrap    # 95% intervals of T01, T04 (no-code row) and T06 (top-1)
python -m injection.rms_cosine            # T31
```

## Repeat the experiments

1. `pip install -r requirements.txt` (Python 3.11). SemKey and SpikeGPT scripts use `requirements-legacy.txt` (Python 3.10).
2. Choose a working folder: `export EEG2TEXT_WORK=/path/with/space`. Every script finds its files through [paths.py](paths.py).
3. Get the data: [data/README.md](data/README.md). Get the third-party code: [baselines/README.md](baselines/README.md).
4. Follow the commands that `--rerun` prints.

The training and probe scripts are the ones that produced the stored results, with only their locations changed
([CHANGES.md](CHANGES.md)). They were not run again after that change. Several check the SHA-256 of the scripts and files
they depend on, so editing one of those stops the next one on purpose.

## Where things are

| Folder | Content |
|---|---|
| [data/](data/README.md) | download and preprocessing; no data |
| [controls/](controls/README.md) | control inputs for the SpikeGPT-based generator, decision rules |
| [probes/](probes/README.md) | word, template, sentence, scaling and eye-channel probes |
| [generators/](generators/README.md) | training and evaluation of the generators without injection |
| [injection/](injection/README.md) | the same generators with a known code added to the EEG |
| [listening/](listening/README.md) | listening EEG: acoustic controls, nested comparison, simulations |
| [baselines/](baselines/README.md) | how to fetch the third-party code, and our patches |
| [evaluation/](evaluation/README.md) | intervals and re-aggregation |
| [experiments/](experiments/README.md) | one function per table |
| [results/](results/README.md) | stored results without any text of the corpora |

## Tables

The scripts use the names T01 to T31. The second column gives the table number in the paper, in the same order.

| Table | In the paper | Content | Code |
|---|---|---|---|
| T01 | 2 | generators, EEG against controls: input replaced at test time, or one model per input | `generators/`, `generators/substitution/`, `controls/spikegpt/`, `evaluation/` |
| T02 | 1 | what each control satisfies | definitions, `listening/`, `probes/template/` |
| T03 | 12 | reading probes | `probes/word/`, `probes/template/` |
| T04, T21, T22, T31 | 22; 23; 24; 25 | injection into the BART and Flan-T5 adapters | `injection/`, `generators/flan_t5/` |
| T05, T12 | 3; 11 | decision rules on simulated data | `listening/`, `controls/decision_rules/` |
| T06, T07, T08 | 5; 6; 7 | SpikeGPT-based generator | `controls/spikegpt/`, `baselines/spikegpt_eeg2text/` |
| T09, T10, T11 | 8; 9; 10 | listening EEG | `listening/` |
| T13, T14, T18 | 13, 14; 15; 17 | word probes | `probes/word/` |
| T15, T16, T17 | 16; 18; 19 | template probes | `probes/template/` |
| T19 | 26 | sentence probe next to generator scores | `probes/sentence/`, `generators/` |
| T20 | 20 | amount of training data | `probes/scaling/` |
| T23 | 27 | choice of the Flan-T5 schedule | `generators/flan_t5/` |
| T24 | 30 | longer BART training | `generators/bart/`, `injection/bart/` |
| T25, T26 | 28; 29 | BrainTranslator, 5 and 30 epochs | `generators/braintranslator/` |
| T27, T28 | 31; 32 | SemKey | `generators/semkey/` |
| T29 | 4 | units and repeats of every experiment | `experiments/tables/` |
| T30 | 21 | eye channels removed | `probes/ocular/` |
| TEXT | – | numbers in the text that are in no table | `evaluation/donor_counts.py` and the folders above |

## Limits

- The code of the SpikeGPT-based generator is included, but its trained checkpoints are not. T06-T08 and its rows in T01 can
  be rebuilt from stored results; the original runs cannot be repeated exactly without the checkpoints and the archived
  outputs ([details](baselines/spikegpt_eeg2text/README.md)).
- Generated sentences, sentence splits and word lists contain corpus text and are left out. Per-query numbers replace them.

## Licence

MIT, see [LICENSE](LICENSE). It does not cover the SpikeGPT-EEG2Text code in `baselines/spikegpt_eeg2text/code/`, which is
included with the permission of its author, or the lines of other projects in that code and in three small patches:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
