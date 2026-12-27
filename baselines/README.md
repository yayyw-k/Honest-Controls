# Third-party code

`bash baselines/setup.sh` clones the public repositories and applies the patches in `patches/`. The patches contain a few
lines of those repositories. The SpikeGPT-EEG2Text code is included in `spikegpt_eeg2text/code/`. All of this keeps its own terms:
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

| Name | Repository | Commit | Licence | Our change |
|---|---|---|---|---|
| EEG-To-Text (BrainTranslator) | github.com/MikeWangWZHL/EEG-To-Text | `a07cf914` | no licence file found | words without a fixation no longer stop the conversion; one unused import removed so that a current `transformers` works |
| SemKey | github.com/xmed-lab/SemKey | `9db87a35` | MIT | training can resume from `SEMKEY_RESUME_CKPT` |
| SpikeGPT (backbone) | github.com/ridgerchu/SpikeGPT | not pinned | BSD 2-Clause | none |
| SpikeGPT-EEG2Text | none; included here | – | included with permission, no licence given | comments and messages translated: [spikegpt_eeg2text/README.md](spikegpt_eeg2text/README.md) |

```bash
bash baselines/setup.sh                      # EEG-To-Text and SemKey
bash baselines/setup.sh spikegpt-backbone    # SpikeGPT
```

`setup.sh` also links `datasets` and `semkey` in the working folder to the clones. Place the ZuCo Matlab files as the
EEG-To-Text and SemKey READMEs describe.
