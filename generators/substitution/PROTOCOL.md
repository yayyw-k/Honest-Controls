# Replacing the input at test time

English translation of the plans that were fixed before each run, shortened by server details (free disk space, GPU load, folder names).
Both parts are post hoc: they were planned after the retraining results of T01 were known.

**Question.** If a generator trained on EEG is left as it is and only its test input is replaced, how much does its score change?
This is the design of the SpikeGPT-based generator in T01 and T06.

## Part 1. BART, seeds 101, 503, 907, 1613, 2027

**Models.** The five saved EEG-trained models, trained later than the first five seeds with the same code, data and settings. No training.
The seeds of T01 had no saved models. The plan was to report these five seeds in a separate table and not to mix them into T01.

**Inputs.**

| Input | Construction |
|---|---|
| EEG | unchanged |
| Matched shuffle | EEG of another sentence, same participant, same number of words; donors drawn with `default_rng(seed)` in the order train, val, test |
| Noise | normal draws with the mean and SD of each feature in the training EEG; item seed `seed + i*1009 + 2*1000003`; empty slots stay 0 |

`seed` is the training seed, so donors and noise equal the test inputs of the retraining runs with the same seed.

**Fixed.** 602 queries (12 participants, 51 sentences); free generation, greedy, at most 96 tokens, batch 16; the original scoring functions.

**Order and stopping rule.**
1. Check the hashes of code, checkpoints and data. Stop if one differs.
2. Generate from EEG for all five seeds. All 602 outputs must equal the stored ones and the scores must agree within 1e-9.
3. If one seed fails, stop: no shuffle or noise run, no relaxed criterion.
4. Otherwise generate shuffle and noise once per seed, and report everything.

**Statistics.** Crossed bootstrap over participants, sentences and seeds, 100,000 draws, `default_rng(0)`, 95% intervals.
Primary: EEG - shuffle and EEG - noise in BLEU-1. Secondary: top-1, mean rank, token F1. No correction for multiple comparisons.

**Reading.** An interval that excludes 0: a difference was detected. Otherwise: not detected. No equivalence margin was set, so "no difference" is
not a permitted conclusion. If only EEG - noise is large, the unfamiliar kind of input may be the reason; it is not evidence of information in the EEG.

## Part 2. BART, Flan-T5 and BrainTranslator, seeds 42, 123, 312, 2026, 3407

**Known at the start.** The SpikeGPT-based generator fell from 7.61 to 0.32 with noise. The BART models of part 1 did not:
EEG - noise -0.37 [-1.19, 0.31], EEG - shuffle +0.10 [-0.38, 0.57] in BLEU-1. All retraining results of T01.

**Models.** The EEG models of T01 had not been saved, so each was trained again with the same code, settings and seed.

| Model | Settings | Epoch used | Queries, candidates |
|---|---|---|---|
| BART | 1 epoch, batch 16, lr 2e-5 | last | 602, 51 |
| Flan-T5 | 3 epochs, batch 16, lr 2e-5, stored input scale of the seed (about 12) | last | 602, 51 |
| BrainTranslator | up to 30 epochs, batch 32, SGD, lr 5e-7, original early stopping | lowest dev loss | 371, 40 |

**Inputs.** The donors and noise of the T01 runs with the same seed. For BrainTranslator the noise is drawn in the original order
(train, dev, test) and its statistics are compared with the stored ones. Generation and scoring as in the original code (BrainTranslator: beam 5).

**Order and stopping rule.** Seed 42 first. The retrained model must reproduce every stored EEG output and all scores within 1e-9; then shuffle and
noise are given once, and the other seeds follow. If a seed fails, that model stops there and the difference is reported; settings are not adjusted.

**Statistics and reading.** As in part 1.

## What happened

- Every EEG run of both parts reproduced its stored output exactly (`results/F/substitution/replay_check.json`). Nothing was stopped or repeated.
- **Deviation:** the ten BART seeds were pooled in T01. This was decided after both sets had been seen.
