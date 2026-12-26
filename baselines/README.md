# Third-party code

No third-party file is redistributed. `bash baselines/setup.sh` clones the repositories at the audited commits and applies
the patches in `patches/`. The patches contain a few lines of those repositories, which keep their own terms:
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

| Name | Repository | Commit | Licence | Our change |
|---|---|---|---|---|
| EEG-To-Text (BrainTranslator) | github.com/MikeWangWZHL/EEG-To-Text | `a07cf914` | no licence file found | words without a fixation no longer stop the conversion; one unused import removed so that a current `transformers` works |
| SemKey | github.com/xmed-lab/SemKey | `9db87a35` | MIT | training can resume from `SEMKEY_RESUME_CKPT` |
| SpikeGPT (backbone) | github.com/ridgerchu/SpikeGPT | not pinned | BSD 2-Clause | none |
| SpikeGPT-EEG2Text | not public | – | none given | [spikegpt_eeg2text/README.md](spikegpt_eeg2text/README.md) |

```bash
bash baselines/setup.sh                      # EEG-To-Text and SemKey
bash baselines/setup.sh spikegpt-backbone    # SpikeGPT
```

`setup.sh` also links `datasets` and `semkey` in the working folder to the clones. Place the ZuCo Matlab files as the
EEG-To-Text and SemKey READMEs describe.
