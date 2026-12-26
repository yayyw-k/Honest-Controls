# Does EEG-to-text read the EEG? Controls, probes and injection tests

Anonymous code and results for a paper under review. The repository audits EEG-to-text generators and EEG probes with
matched controls: every claim compares the true EEG with EEG of another sentence that has the same length and mask, and
a known code is injected to show whether a method could have found word information at all.

## Rebuild the tables

No data, GPU or extra package is needed; the numbers are computed from the stored results in `results/`.

```bash
python -m experiments T05             # one table
python -m experiments all             # all 31 tables, compared cell by cell with the reported values
python -m experiments T05 --verbose   # every cell with its unrounded value and source file
python -m experiments T05 --rerun     # commands of the underlying experiments (printed, not started)
```

Two further checks need only NumPy:

```bash
python -m evaluation.crossed_bootstrap    # 95% intervals of T01, T04 (no-code row) and T06 (top-1)
python -m injection.rms_cosine            # T31
```

**Three cells of T03 are PENDING:** the gate of the template rows raw TSR, deconvolved NR and deconvolved TSR. The 0.1%
injection was never run for them. All other cells of T03 are final.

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

| Table | Content | Code |
|---|---|---|
| T01 | generators, EEG against controls | `generators/`, `controls/spikegpt/`, `evaluation/` |
| T02 | what each control satisfies | definitions, `listening/`, `probes/template/` |
| T03 | reading probes (3 gate cells **PENDING**) | `probes/word/`, `probes/template/` |
| T04, T21, T22, T31 | injection into the BART and Flan-T5 adapters | `injection/`, `generators/flan_t5/` |
| T05, T12 | decision rules on simulated data | `listening/`, `controls/decision_rules/` |
| T06, T07, T08 | SpikeGPT-based generator | `controls/spikegpt/` |
| T09, T10, T11 | listening EEG | `listening/` |
| T13, T14, T18 | word probes | `probes/word/` |
| T15, T16, T17 | template probes | `probes/template/` |
| T19 | sentence probe next to generator scores | `probes/sentence/`, `generators/` |
| T20 | amount of training data | `probes/scaling/` |
| T23 | choice of the Flan-T5 schedule | `generators/flan_t5/` |
| T24 | longer BART training | `generators/bart/`, `injection/bart/` |
| T25, T26 | BrainTranslator, 5 and 30 epochs | `generators/braintranslator/` |
| T27, T28 | SemKey | `generators/semkey/` |
| T29 | units and repeats of every experiment | `experiments/tables/` |
| T30 | eye channels removed | `probes/ocular/` |

## Limits

- The code and checkpoint of the SpikeGPT-based generator are not included, so T06-T08 and its rows in T01 can be
  rebuilt from stored results but not run again ([details](baselines/spikegpt_eeg2text/README.md)).
- Generated sentences, sentence splits and word lists contain corpus text and are left out. Per-query numbers replace them.

## Licence

MIT, see [LICENSE](LICENSE). Three small patches contain lines of other projects and keep the terms of those projects:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
