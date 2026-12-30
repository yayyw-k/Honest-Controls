# Honest Controls for EEG-to-Text Decoding

Beomjun Kim¹\*, Yewon Kim¹\*, Hoonki Lee², Sangyeob Kim¹†

¹ Yonsei University, ² Agency for Defense Development. \* Equal contribution. † Corresponding author.

Code and results for the paper. We test whether EEG-to-text models score higher on real EEG than on matched control inputs
(shuffled EEG, noise, length only), and whether they would pick up word information if it were there.

## Tables

All tables can be rebuilt from the files in `results/`. This needs only Python, no data or GPU.

```bash
python -m experiments all            # all tables
python -m experiments T05            # one table
python -m experiments T05 --verbose  # with unrounded values and source files
python -m experiments T05 --rerun    # print the commands of the original experiments
python -m experiments text           # numbers that appear only in the text
```

T01-T31 are our own table names, see [experiments/README.md](experiments/README.md) for the numbers in the paper.

To recompute the confidence intervals (needs NumPy):

```bash
python -m evaluation.crossed_bootstrap
```

## Running the experiments

```bash
pip install -r requirements.txt      # Python 3.11; SemKey and SpikeGPT: requirements-legacy.txt, Python 3.10
export EEG2TEXT_WORK=/path/to/workdir
bash baselines/setup.sh              # third-party code
```

Then prepare the data ([data/README.md](data/README.md)) and use the commands printed by `--rerun`.

The scripts are the ones we used, but paths were changed for the release and we have not rerun them since
([CHANGES.md](CHANGES.md)). Some of them check the SHA-256 of other scripts and stop if those were edited.

## Folders

- `data/`: download and preprocessing
- `controls/`: control inputs and decision rules
- `probes/`: word, template and sentence probes
- `generators/`: BART, Flan-T5, BrainTranslator, SemKey
- `injection/`: generators with a known signal added to the EEG
- `listening/`: listening EEG
- `baselines/`: third-party code and patches
- `evaluation/`: bootstrap intervals
- `experiments/`, `results/`: tables and stored results

## Not included

- EEG data, and anything with corpus text (generated sentences, splits, word lists). `results/` has per-query numbers instead.
- Checkpoints of the SpikeGPT-based generator. Without them T06-T08 and the SpikeGPT rows of T01 can be rebuilt from
  `results/`, but not rerun exactly ([details](baselines/spikegpt_eeg2text/README.md)).

## License

MIT ([LICENSE](LICENSE)), except `baselines/spikegpt_eeg2text/code/`, which is included with the permission of its author,
and the third-party lines in that code and in our patches. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
