# Third-party material

The MIT licence in [LICENSE](LICENSE) covers our own code and stored numbers. It does **not** cover the third-party lines
listed here, or the code, models and data that the scripts download.

| File | Contains | Terms |
|---|---|---|
| `baselines/patches/semkey_resume.patch` | 7 lines of SemKey (`train/train_parallel.py`), one of them changed by us | MIT, notice below |
| `baselines/patches/eeg-to-text_empty_fixation.patch` | 1 line of EEG-To-Text and the line that Git adds as context | no licence found in that repository; its authors keep all rights; not covered by our licence |
| `baselines/patches/eeg-to-text_model_decoding_audit.patch` | 1 import line of EEG-To-Text and the line that Git adds as context | the same |

Fetched by `baselines/setup.sh` and not included: EEG-To-Text (no licence found), SemKey (MIT), SpikeGPT (BSD 2-Clause).
Not included and not fetched: SpikeGPT-EEG2Text (unpublished, no licence). Corpora: see [data/README.md](data/README.md).

## SemKey

Source: github.com/xmed-lab/SemKey, commit `9db87a35c11be53d5132ea592a3dfe17753f354b`

```text
MIT License

Copyright (c) 2026 Yuchen Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
