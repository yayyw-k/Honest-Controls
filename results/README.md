# Stored results

`<group>/Txx.csv` holds one row per table cell: reported value, recomputed value, source file, state. The other files are the
outputs of the experiments that these values are computed from.

| Group | Tables |
|---|---|
| `Main/` | T01, T02, T03, T04, T05, TEXT |
| `A/` | T29 |
| `C/` | T06, T07, T08 |
| `D/` | T09, T10, T11, T12 |
| `E/` | T13, T14, T15, T16, T17, T18, T20, T30 |
| `F/` | T19, T21, T22, T23, T25, T26, T31 |
| `G/` | T24 |
| `H/` | T27, T28 |

**T01 and the BART seeds.** T01 uses ten BART seeds: 42, 123, 312, 2026 and 3407 in `F/bart_adapter/final/`, and 101, 503, 907, 1613 and 2027 in
`F/bart_adapter/later_seeds/`. The audit was extended to ten seeds after the first five had been analysed. T04, T19, T21, T22, T24 and T31 use the
first five only. `Main/crossed_ci.csv` has the intervals of the first five ("BART"), the later five and all ten.

**Input replaced at test time.** `F/substitution/` holds the scores of models trained on EEG that receive a shuffled or noise input at test time
([protocol](../generators/substitution/PROTOCOL.md)). Their EEG scores are those of the EEG runs in the folders above; `replay_check.json` records
that these runs were reproduced exactly. This analysis is post hoc, and the decision to pool the ten BART seeds was made after both sets had been seen.
No equivalence margin was set: an interval that includes 0 means that no difference was detected, not that there is none.

**T02.** ∼: depends on the processing that follows; ?: not verified. The numbers next to the marks are supporting values from the text and other tables.

**T03.** For the template rows the gate gives the smallest injected dose that is detected, if it is not 0.1%: ✓ (0.3%) for deconvolved NR
and TSR. "Within ±2 pp" is – where no record shows that the margin was fixed before the result (the two ridge rows on ZuCo 1.0 and
the template rows).

**TEXT.** `Main/TEXT.csv` checks numbers that the paper gives only in its text. `A/donors/` counts, per test query, the donors that could be drawn, and how often
one recording was used. For BrainTranslator, whose donors were not stored, they were drawn again with the original rule and seeds. `C/spikegpt_shared/items_outputs.csv`
has the top-1 score with whitespace splitting and a number per distinct output; it contains no text.

**T30.** The R² values marked ‡ come from one random set of 20 channels and change with the set. Top-1 and bits are over 20 other sets.

**Injection tests for NR and TSR.** `E/template_injection_NR_TSR/` holds their results ([protocol](../probes/template/injection_NR_TSR/PROTOCOL.md)).
The natural condition was computed again there; its estimates equal those in `E/template_label_null/`, while its intervals can
differ slightly because the random draws come in another order. T03, T15 and T17 use `E/template_label_null/` for the natural deconvolved rows.

**Changes to the stored files.** Absolute paths, time stamps and lists of words or tokens were removed. The
`items*.csv` files are new: they replace the generated sentences with, per query, the participant, a sentence number, matched
words, output and reference length, and the retrieval score. No file contains a sentence of a corpus.
Rows of a condition that the paper does not report were removed from the two `bootstrap_paired_ci.csv` files of BrainTranslator.
