# Third-party code

```bash
bash baselines/setup.sh                      # EEG-To-Text and SemKey
bash baselines/setup.sh spikegpt-backbone    # SpikeGPT
```

This clones the repositories, applies our patches and links `datasets` and `semkey` in the working folder. Place the ZuCo Matlab
files as the EEG-To-Text and SemKey READMEs describe.

| Name | Repository | Commit | License | Our change |
|---|---|---|---|---|
| EEG-To-Text (BrainTranslator) | github.com/MikeWangWZHL/EEG-To-Text | `a07cf914` | no license file found | handle words without a fixation, remove an unused import |
| SemKey | github.com/xmed-lab/SemKey | `9db87a35` | MIT | resume from `SEMKEY_RESUME_CKPT` |
| SpikeGPT (backbone) | github.com/ridgerchu/SpikeGPT | not pinned | BSD 2-Clause | none |
| SpikeGPT-EEG2Text | [included](spikegpt_eeg2text/README.md) | | with permission, no license given | comments and messages translated |

See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for the terms.
