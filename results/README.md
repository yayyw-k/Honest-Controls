# Stored results

`<group>/Txx.csv` holds one row per table cell: reported value, recomputed value, source file, state. The other files are the
outputs of the experiments that these values are computed from.

| Group | Tables |
|---|---|
| `Main/` | T01, T02, T03, T04, T05 |
| `A/` | T29 |
| `C/` | T06, T07, T08 |
| `D/` | T09, T10, T11, T12 |
| `E/` | T13, T14, T15, T16, T17, T18, T20, T30 |
| `F/` | T19, T21, T22, T23, T25, T26, T31 |
| `G/` | T24 |
| `H/` | T27, T28 |

**T03.** For the template rows the gate gives the smallest injected dose that is detected, if it is not 0.1%: ✓ (0.3%) for deconvolved NR
and TSR. "Within ±2 pp" is – where no record shows that the margin was fixed before the result (the two ridge rows on ZuCo 1.0 and
the template rows).

**Post hoc test.** `E/template_injection_NR_TSR/` was added after the natural-EEG results and the SR injection results had been seen; the rules
were fixed before the runs ([protocol](../probes/template/injection_NR_TSR/PROTOCOL.md)). The natural condition was computed again there;
its estimates equal those in `E/template_label_null/`, while its intervals can differ slightly because the random draws come in
another order. T03, T15 and T17 use `E/template_label_null/` for the natural deconvolved rows.

**Changes to the stored files.** Absolute paths, time stamps and lists of words or tokens were removed. The four
`items*.csv` files are new: they replace the generated sentences with, per query, the participant, a sentence number, matched
words, output and reference length, and the retrieval score. No file contains a sentence of a corpus.
`F/bart_adapter/bootstrap_paired_ci.csv` comes from an earlier bootstrap; T01 uses `Main/crossed_ci.csv` instead.
