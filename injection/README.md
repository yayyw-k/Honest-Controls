# Injection

We add a code for the target words to the EEG. A generator that can use word information should then score higher.

Run in this order (each script checks the hashes of the earlier ones):

1. `bart/EA_pilot_1pct_maskaware_v2.py`, `EA_full_1214.py`: first designs (T04)
2. `bart/EA_followup_1214_gpu67.py EA1`, `EA2`: word keys (T03, T04, T21, T24)
3. `bart/ea4_original.py`: aligned with the word embeddings, 30% (T04, T22, T31)
4. `bart/ea5_original.py`: `EA5a` unaligned 30%, `EA5b` aligned 1, 3 and 10% (T04, T22, T31)
5. `bart/x2.py`: three more seeds and the summary (T04, T22, T31)
6. `bart/EA3_fixed_gpu67_1215.py`: up to 10 epochs (T24)

`rms_cosine.py` collects the values of T31. The Flan-T5 runs are the conditions `aligned` and `unaligned` in
`generators/flan_t5/`.

GPU numbers are hard-coded: 3 in the pilot, 2 and 3 in `EA_full_1214.py`, 6 and 7 in the `gpu67` scripts and `ea4_original.py`.
