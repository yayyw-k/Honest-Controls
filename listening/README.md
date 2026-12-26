# Listening EEG

| Script | What it does | Tables |
|---|---|---|
| `prepare_language.py` | word-level language regressors from a public language model | T11 |
| `audio.py`, `trf_injection.py` | shared code: loading, ridge regression, injection | T09, T11 |
| `final_audit.py p1` | template retrieval under every control | T02, T09 |
| `final_audit.py p2`, `e1` | nested comparison, language regressors | T11 |
| `matched_real_eeg_audit.py`, `learned_followup.py R4` | learned contrastive decoder on two participant folds | T10 |
| `remaining.py r1` | first simulations; `followup_v5.py R1` checks itself against them | T05, T12 |
| `followup_v5.py R1` | 300 simulated data sets for the decision rules | T05, T12 |
| `followup_v5.py R7` | nested comparison with a known injected component | T11 |

`fwd` is the audiobook played forward (19 listeners), `rev` played backward (10 listeners).
`python -m experiments T11 --rerun` prints the full order.
