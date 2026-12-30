# Results

`<group>/Txx.csv` has one row per table cell with the reported value, the recomputed value and the source file. The rest are the
outputs of the experiments. Absolute paths, time stamps and corpus text were removed; the `items*.csv` files give the
per-query numbers instead of the generated sentences.

| Folder | Tables |
|---|---|
| `Main/` | T01-T05, TEXT |
| `A/` | T29 |
| `C/` | T06-T08 |
| `D/` | T09-T12 |
| `E/` | T13-T18, T20, T30 |
| `F/` | T19, T21-T23, T25, T26, T31 |
| `G/` | T24 |
| `H/` | T27, T28 |

Notes:

- T01 uses ten BART seeds: 42, 123, 312, 2026, 3407 (`F/bart_adapter/final/`) and 101, 503, 907, 1613, 2027
  (`F/bart_adapter/later_seeds/`). The last five were added after we had analysed the first five, and we decided to pool
  them after seeing both. The other BART tables use the first five. `Main/crossed_ci.csv` has the intervals for each set.
- `F/substitution/` (input replaced at test time) is a post hoc analysis without an equivalence margin. An interval that
  includes 0 means we detected no difference, not that there is none.
- T02: ∼ depends on later processing, ? not verified.
- T03: ✓ (0.3%) is the smallest injected dose that was detected, if not 0.1%. "Within ±2 pp" is – where we have no record
  that the margin was fixed before the result.
- T30: R² values marked ‡ come from one random set of 20 channels and change with the set. Top-1 and bits use 20 other sets.
- `E/template_injection_NR_TSR/` recomputes the natural condition. The estimates equal those in `E/template_label_null/`, which the
  tables use, but the intervals differ slightly because the random draws come in another order.
- `A/donors/`: the BrainTranslator donors were not stored, so we drew them again with the original rule and seeds.
- Rows for a condition that is not in the paper were removed from the two BrainTranslator `bootstrap_paired_ci.csv` files.
