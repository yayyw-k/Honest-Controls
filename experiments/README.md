# Tables

`python -m experiments T05` recomputes a table and compares it with the paper. A cell that does not match is marked
`DIFFERENT` and the exit code is 1. `definition` means the cell is not a number, `not reported` that the paper has a dash.
`--write` updates the CSV in `results/`.

| Name | Paper | Content | Code |
|---|---|---|---|
| T01 | 2 | generators, EEG vs. controls | `generators/`, `controls/spikegpt/` |
| T02 | 1 | properties of the controls | |
| T03 | 12 | reading probes | `probes/word/`, `probes/template/` |
| T04 | 22 | injection, BART and Flan-T5 | `injection/`, `generators/flan_t5/` |
| T05 | 3 | decision rules, simulated | `listening/`, `controls/decision_rules/` |
| T06-T08 | 5-7 | SpikeGPT-based generator | `controls/spikegpt/` |
| T09-T11 | 8-10 | listening EEG | `listening/` |
| T12 | 11 | decision rules, simulated | `listening/`, `controls/decision_rules/` |
| T13 | 13, 14 | word probes | `probes/word/` |
| T14 | 15 | word probes | `probes/word/` |
| T15 | 16 | template probes | `probes/template/` |
| T16 | 18 | template probes | `probes/template/` |
| T17 | 19 | template probes | `probes/template/` |
| T18 | 17 | word probes | `probes/word/` |
| T19 | 26 | sentence probe and generator scores | `probes/sentence/` |
| T20 | 20 | amount of training data | `probes/scaling/` |
| T21 | 23 | injection | `injection/`, `generators/flan_t5/` |
| T22 | 24 | injection | `injection/`, `generators/flan_t5/` |
| T23 | 27 | Flan-T5 schedule | `generators/flan_t5/` |
| T24 | 30 | longer BART training | `generators/bart/`, `injection/bart/` |
| T25 | 28 | BrainTranslator, 5 epochs | `generators/braintranslator/` |
| T26 | 29 | BrainTranslator, 30 epochs | `generators/braintranslator/` |
| T27 | 31 | SemKey | `generators/semkey/` |
| T28 | 32 | SemKey | `generators/semkey/` |
| T29 | 4 | units and repeats | |
| T30 | 21 | eye channels removed | `probes/ocular/`, `probes/sentence/` |
| T31 | 25 | size and direction of the injected code | `injection/rms_cosine.py` |
| TEXT | | numbers given only in the text | `evaluation/donor_counts.py` |
