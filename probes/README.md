# Probes

**word/**
- `r9word_original.py`: ridge (T03, T13, T18)
- `x4.py`: MLP, 3 seeds (T03, T13, T14)
- `y4.py`: injected codes that only a nonlinear probe can read (T14)
- `y6.py`: MLP with participant identity (T03, T14)
- `y11.py`: ZuCo 2.0 (T03, T14, T18)

**template/**
- `master5_artifact_controls.py`: shared code (T16, T17)
- `eb_partial.py SR`, `eb_partial_calrefs_v2.py NR`: shuffle floor (T16, T17)
- `x1.py`: TSR, top-1 only (T03, T17)
- `y5.py`: injected waveform, SR (T03, T15, T17)
- `y9.py`: labels shuffled before deconvolution (T03, T15-T17)
- `injection_NR_TSR/run.sh`: same injections for NR and TSR (T03, T15, T17), see [PROTOCOL.md](template/injection_NR_TSR/PROTOCOL.md).
  It replays SR first and stops if `y5.py` and `y9.py` are not reproduced.

**sentence/**
- `matched_information_budget.py`, `matched_information_budget_extended.py`, `reading_followup.py R11`: sentence probe (T19)
- `reading_followup.py R12`, `R13`: random channel sets (T30), template bits (T16)

**scaling/** `zuco_word_scaling_v2.py`, `r6_followup.py` (T20)

**ocular/** `frp_probes.py`, `probes.py` (T30)

Notes:
- The word probes need the designs from `injection/bart/EA_followup_1214_gpu67.py` and `ea4_original.py`.
- `eb_partial.py`, `eb_partial_calrefs_v2.py`, `x1.py` and `y5.py` check the hash of `master4_reading.json`, which
  `master5_artifact_controls.py reading` writes. If you generate it again, update the hash.
- We could not get a floor for the raw TSR template, and did not test injection on raw NR.
