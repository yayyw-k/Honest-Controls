# Third-party material

The MIT licence in [LICENSE](LICENSE) covers our own code and stored numbers. It does **not** cover the third-party lines
listed here, or the code, models and data that the scripts download.

| File | Contains | Terms |
|---|---|---|
| `baselines/spikegpt_eeg2text/code/` | the SpikeGPT-EEG2Text code | included with permission; no licence given; not covered by our licence, see below |
| `baselines/spikegpt_eeg2text/code/src/models/spikegpt_backbone.py` | also adapted parts of SpikeGPT and RWKV-LM | BSD 2-Clause and Apache 2.0, notices below |
| `baselines/patches/semkey_resume.patch` | 7 lines of SemKey (`train/train_parallel.py`), one of them changed by us | MIT, notice below |
| `baselines/patches/eeg-to-text_empty_fixation.patch` | 1 line of EEG-To-Text and the line that Git adds as context | no licence found in that repository; its authors keep all rights; not covered by our licence |
| `baselines/patches/eeg-to-text_model_decoding_audit.patch` | 1 import line of EEG-To-Text and the line that Git adds as context | the same |

Fetched by `baselines/setup.sh` and not included: EEG-To-Text (no licence found), SemKey (MIT), SpikeGPT (BSD 2-Clause).
Corpora: see [data/README.md](data/README.md).

## SpikeGPT-EEG2Text

`baselines/spikegpt_eeg2text/code/` is the work of another author and is included with that author's permission.
No licence was given with the code, so it is not covered by our MIT licence; ask its author before you reuse it.
We translated comments and messages into English and changed the default configuration name; the code is otherwise unchanged.

One file in it, `src/models/spikegpt_backbone.py`, adapts parts of `src/model.py` of SpikeGPT, which in turn builds on RWKV-LM.
Those parts keep the two licences below. The spiking neuron and its surrogate gradient behave like those of spikingjelly but
are written anew. The data rules follow EEG-To-Text; no lines of either project were found in the code.

### SpikeGPT

Source: github.com/ridgerchu/SpikeGPT

```text
BSD 2-Clause License

Copyright (c) 2023, Ruijie Zhu

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### RWKV-LM

Source: github.com/BlinkDL/RWKV-LM, Apache License 2.0: [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt). The time-mixing and
channel-mixing layers were changed: no CUDA kernel, plain PyTorch recursion, single-step decoding.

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
