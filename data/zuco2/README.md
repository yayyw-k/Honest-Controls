# ZuCo 2.0

Only used by `probes/word/y11.py`.

1. Download the Matlab files of the normal-reading task from OSF `2urht`.
2. Convert them with `util/construct_dataset_mat_to_pickle_v2.py` from EEG-To-Text (`bash baselines/setup.sh eeg-to-text`).
3. Put `task2-NR-2.0-dataset.pickle` and the ZuCo 1.0 file `task2-NR-dataset.pickle` in `$EEG2TEXT_WORK/zuco2/pickle/`, or set `ZUCO2_PICKLE`.

We used an existing copy of the pickle and have not compared it with a newly converted one.
