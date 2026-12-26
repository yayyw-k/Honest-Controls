"""Broderick 2018 Dryad originals (doi:10.5061/dryad.070jc) → input of the listening probes.

The original EEG is time-locked to the speech onset (128 Hz, 128 ch + 2 mastoids, unfiltered, no reference).
  → mastoid average reference, 0.5–15 Hz, 100 Hz → bro_feat_<cond>/sub-XX_run-YY.npz (eeg (128, T))
Stimuli: the original envelope and bro_feat/stim_run-YY.npz (wav envelope + all TextGrid words) agree at lag 0 with r≈0.93
  fwd : bro_feat/stim_run-YY.npz copied as is
  rev : played backward; envelope reversed, onsets recomputed, no words
The EEG of OpenNeuro ds004408 is not used: its audio alignment could not be reproduced (no envelope response; a control with the wrong audio showed that the alignment peaks were noise).

Usage: python data/listening/broderick_dryad_extract.py fwd|rev [subject number ...]
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import os, sys, glob, re
import numpy as np, scipy.io as sio
from scipy.signal import resample_poly
import mne

ROOT = str(_paths.WORK/'reading')
SRC = {'fwd': f'{ROOT}/data/broderick_dryad/Natural Speech/EEG',
       'rev': f'{ROOT}/data/broderick_dryad/Natural Speech - Reverse/EEG'}


def stims(cond):
    out = f'{ROOT}/bro_feat_{cond}'; os.makedirs(out, exist_ok=True)
    for f in sorted(glob.glob(f'{ROOT}/bro_feat/stim_run-*.npz')):
        d = dict(np.load(f))
        if cond == 'rev':
            env = d['env'][::-1].copy(); ons = np.clip(np.diff(env, prepend=env[0]), 0, None)
            d = dict(env=env, onset=ons.astype(np.float32), w_on=np.array([]), w_off=np.array([]), word=np.array([]), dur=d['dur'])
        np.savez_compressed(f'{out}/{os.path.basename(f)}', **d)


def subject(cond, n):
    out = f'{ROOT}/bro_feat_{cond}'
    for f in sorted(glob.glob(f'{SRC[cond]}/Subject{n}/Subject{n}_Run*.mat')):
        r = int(re.search(r'Run(\d+)', f).group(1))
        dst = f'{out}/sub-{n:02d}_run-{r:02d}.npz'
        if os.path.exists(dst): continue
        m = sio.loadmat(f); x = m['eegData'].astype(np.float64).T; ms = m['mastoids'].astype(np.float64).T
        fs = float(np.squeeze(m['fs']))
        x = x - ms.mean(0, keepdims=True)                                 # mastoid average reference
        x = mne.filter.filter_data(x, fs, 0.5, 15.0, verbose='error')
        x = resample_poly(x, 25, 32, axis=1)                               # 128 → 100 Hz
        np.savez_compressed(dst, eeg=x.astype(np.float32), align_ratio=99.0, offset=0)
        print(f'{cond} sub{n:02d} run{r:02d}: T={x.shape[1]}', flush=True)


if __name__ == '__main__':
    cond = sys.argv[1]; stims(cond)
    subs = [int(a) for a in sys.argv[2:]] or sorted(int(re.search(r'Subject(\d+)$', d).group(1))
                                                   for d in glob.glob(f'{SRC[cond]}/Subject*'))
    for n in subs: subject(cond, n)
