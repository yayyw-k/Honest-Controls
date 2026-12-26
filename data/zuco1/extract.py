"""ZuCo 1.0 resultsXXX_<task>.mat → features/<task>_<subj>.pkl

Uses the same fields as the preprocessing of EEG-To-Text (Wang & Ji 2022).
  per word    : {FFD,GD,TRT}_{t1,t2,a1,a2,b1,b2,g1,g2}  (105 ch each)  → (3, 8, 105)
             nFixations, FFD, GD, TRT (eye-tracking scalars, ms)
  per sentence: mean_{t1..g2}  (8, 105), the mean over the reading of the sentence
Words without a fixation have no EEG (fix=False).

Usage: python data/zuco1/extract.py SR|NR|TSR [subj ...]
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import os, sys, pickle, glob
import numpy as np, scipy.io as sio

ROOT = str(_paths.WORK/'reading')
BANDS = ['t1', 't2', 'a1', 'a2', 'b1', 'b2', 'g1', 'g2']
MEAS = ['FFD', 'GD', 'TRT']


def arr(x, n=105):
    a = np.asarray(x, dtype=np.float32).ravel()
    return a if a.size == n else None


def scal(x):
    a = np.asarray(x, dtype=np.float64).ravel()
    return float(a[0]) if a.size else 0.0


def one(path):
    sd = sio.loadmat(path, squeeze_me=True, struct_as_record=False)['sentenceData']
    out = []
    for s in np.atleast_1d(sd):
        sent = {'text': str(s.content), 'words': [], 'mean': None}
        m = [arr(getattr(s, 'mean_' + b)) for b in BANDS]
        if all(v is not None for v in m):
            sent['mean'] = np.stack(m)
        ws = s.word
        if isinstance(ws, np.ndarray) and ws.size == 0 or isinstance(ws, float):
            out.append(sent); continue          # sentence without data
        for w in np.atleast_1d(ws):
            ent = {'w': str(w.content), 'nfix': scal(w.nFixations),
                   'FFD': scal(w.FFD), 'GD': scal(w.GD), 'TRT': scal(w.TRT), 'eeg': None}
            feats = [[arr(getattr(w, f'{me}_{b}')) for b in BANDS] for me in MEAS]
            if ent['nfix'] > 0 and all(v is not None for row in feats for v in row):
                ent['eeg'] = np.stack([np.stack(r) for r in feats])      # (3,8,105)
            sent['words'].append(ent)
        out.append(sent)
    return out


if __name__ == '__main__':
    task = sys.argv[1]
    subs = sys.argv[2:]
    os.makedirs(f'{ROOT}/features', exist_ok=True)
    files = sorted(glob.glob(f'{ROOT}/data/zuco1/{task}/results*_{task}.mat'))
    for f in files:
        subj = os.path.basename(f)[7:10]
        if subs and subj not in subs: continue
        dst = f'{ROOT}/features/{task}_{subj}.pkl'
        if os.path.exists(dst): print('skip', dst); continue
        d = one(f)
        nw = sum(len(s['words']) for s in d); nf = sum(w['eeg'] is not None for s in d for w in s['words'])
        pickle.dump(d, open(dst, 'wb'))
        print(f'{task} {subj}: sent={len(d)} words={nw} fixated={nf} mean_ok={sum(s["mean"] is not None for s in d)}', flush=True)
