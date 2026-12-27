# Protocol: injection tests for templates in normal (NR) and task-specific (TSR) reading

English version of the protocol that was fixed before the runs, on 2026-12-26 at 19:58:08 UTC. SHA-256 of the original file:
`b8cb7e992d28eaba17f2b7c8c0644ae17d53511edff14d0876768f32716fee90`. The scripts that were run had these SHA-256 values (the copies here differ
only in their locations and pinned hashes): `y5_task.py` `0b4b43471102e0c9d4dd9c8bcc5efe0fb135f335387a0d280f765ed2c814a4cb`,
`y9_task.py` `64666702d15a0f304489002a72fa4ceb720899eb29d4cd64f8073393716c42b0`.

**Purpose.** Settle three gate cells of T03: templates for raw TSR, deconvolved NR and deconvolved TSR. The tests done for sentiment reading
(SR; `y5.py`, `y9.py`) are repeated with only the reading task changed.

**Status: post hoc.** The tests were added after the natural-EEG results and the SR injection results had been seen. The paper says so.

## 1. Conditions

| Cell | Method | Task | Doses |
|---|---|---|---|
| TSR raw | `y5` | TSR | 0.1%, 0.3%, 1%, 3% |
| NR dec. | `y9` | NR | 0.1%, 0.3%, 1% |
| TSR dec. | `y9` | TSR | 0.1%, 0.3%, 1% |

Only waveforms shared across readers are used. The reader-specific waveforms of `y5` are not run; they are computed after the shared ones and do not affect them.

## 2. Kept the same as for SR (checked in the code)

| Item | Value |
|---|---|
| Waveform | per word: 105 Gaussian channel weights × 300 Gaussian samples (600 ms) filtered to 0.5–15 Hz; waveform seeds 20261222, 20261223, 20261224 |
| Donor maps, `y5` | 20 stored maps of the task (`raw_post_TSR_top1only/TSR_donor_maps.npz`), same rule and base seed (20261215) as the SR maps |
| Donor maps, `y9` | 20 maps from the same function, seed 20261222 and the task number |
| Resampling | crossed bootstrap over readers × word types × waveform seeds, 5,000 draws, seed 20261215, 95% interval |
| Dose | variance measured per reader on sentences that are not used for evaluation |
| Score | 10 readers, 64 candidates, template = mean of the other 9 readers, top-1 |

As in the original, the bootstrap generator of `y9` first serves the natural SR, NR and TSR conditions; they are therefore computed again.

## 3. Differences that come with the task (not settings)

- 3,200 queries for SR, 1,280 each for NR and TSR; 382 / 152 / 140 common words. Intervals can be wider.
- The word lists differ, so the same word gets another waveform than in SR. The rule and the seeds are the same.
- In the NR maps of `y9`, 1 of 152 words (0.7%) keeps its own label; none does in SR and TSR. These maps had already been used for the natural NR condition.

## 4. Decision

- **Detected:** lower limit of the 95% interval of matched − shuffled top-1 above 0. The bits that `y9` also reports are for reference only.
- **Smallest detected dose:** the smallest dose for which that dose and every larger tested dose are detected.
- **Gate:** ✓ if it is 0.1%; otherwise the dose is given, as in "✓ (0.3%)"; × if there is none.
- No correction for multiple comparisons, as for SR.

## 5. Order and stopping

1. Replay SR: `y5` with all shared waveforms, `y9` with one condition (seed 20261222, 0.1%). Per-query values, and the intervals of `y5`, must agree with the stored ones within 1e-9; otherwise stop.
2. Then run the three cells once.
3. Report everything whatever the outcome. No rerun with other conditions. Only a crash may be fixed and rerun, and is recorded.

## 6. Execution

CPU only, 12 cores, low priority, 4 threads per process.

## Outcome (added after the runs)

The replay agreed exactly (largest gap 0). No crash, no rerun. Results: `results/E/template_injection_NR_TSR/`, shown in T15.
Smallest detected dose: raw TSR 0.1%, deconvolved NR 0.3%, deconvolved TSR 0.3%.
