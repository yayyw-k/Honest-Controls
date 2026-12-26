# Injection

A code for the target words is added to the EEG features. If a generator can use word information, its score must rise.

| Script | Code | Tables |
|---|---|---|
| `bart/EA_pilot_1pct_maskaware_v2.py`, `EA_full_1214.py` | first designs; the later scripts load them | T04 |
| `bart/EA_followup_1214_gpu67.py EA1`, `EA2` | word keys: ridge recovery of the code, then training | T03, T04, T21, T24 |
| `bart/ea4_original.py` | aligned with the word embeddings, 30%, seeds 42 and 123 | T04, T22, T31 |
| `bart/ea5_original.py` | `EA5a` unaligned 30%, `EA5b` aligned 1, 3 and 10% | T04, T22, T31 |
| `bart/x2.py` | seeds 312, 2026 and 3407, and the 5-seed summary | T04, T22, T31 |
| `bart/EA3_fixed_gpu67_1215.py` | up to 10 epochs, seeds 42 and 123 | T24 |
| [`flan_t5/`](flan_t5/README.md) | pointer to the Flan-T5 scripts | T04, T22, T23, T31 |
| `rms_cosine.py` | size and direction of the injected code after the adapter's input projection | T31 |

Run them in this order; each checks the SHA-256 of the ones before it. GPU numbers are written in the scripts: 3 in the
pilot, 2 and 3 in `EA_full_1214.py`, 6 and 7 in the `gpu67` scripts and `ea4_original.py`.
