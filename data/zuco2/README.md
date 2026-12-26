# ZuCo 2.0

Used by `probes/word/y11.py` only (T03, T14, T18).

1. Download the Matlab files of the normal-reading task from OSF project `2urht`.
2. Convert them with `util/construct_dataset_mat_to_pickle_v2.py` of the EEG-To-Text repository
   (`bash baselines/setup.sh eeg-to-text`).
3. Put `task2-NR-2.0-dataset.pickle` in `$EEG2TEXT_WORK/zuco2/pickle/`, or set `ZUCO2_PICKLE` to its location.
   `y11.py` also expects the ZuCo 1.0 file `task2-NR-dataset.pickle` in the same folder.

The stored results were computed from an existing copy of this pickle. We have not checked that a newly converted file is
identical to it.
