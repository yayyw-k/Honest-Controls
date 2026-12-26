"""ZuCo 1.0 rawData (105 ch, 500 Hz, continuous per sentence) → FRP locked to the first fixation on each word.

Fixation onset = the sample where word.rawEEG[0] (first fixation segment) starts inside rawData (found by exact match).
Epoch −100 to 600 ms (−50 to +300 samples), mean of the −100 to 0 ms baseline removed, 50 ms bin averages → (105, 14).
Eye-tracking control features: FFD, GD, TRT, nFix, x amplitude of the incoming/outgoing saccade, time to the next fixation onset,
word position in the sentence, on-screen word width.

Usage: python data/zuco1/frp_extract_matched.py SR|NR|TSR [subj ...]   → frp_matched/<task>_<subj>.npz
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import os, sys, glob
import numpy as np, scipy.io as sio
from scipy.signal import butter, sosfiltfilt

ROOT = str(_paths.WORK/'reading')
PRE, POST, BIN = 50, 300, 25          # samples (500 Hz): −100 ms, +600 ms, 50 ms


def seg_list(w):
    r = w.rawEEG
    if isinstance(r, np.ndarray) and r.dtype == object:
        return [np.asarray(x, float) for x in r]
    return [np.asarray(r, float)] if np.size(r) else []


def onset_of(seg, R, index):
    """Where in rawData R (105,T) the first sample of seg (n,105) is."""
    if seg.ndim == 1:
        if seg.size != 105: return None
        seg = seg[None]                     # fixation of one sample
    if seg.ndim != 2: return None           # empty value or scalar
    a = seg if seg.shape[1] == 105 else seg.T
    for t in index.get(float(a[0, 0]), []):
        if t + len(a) <= R.shape[1] and np.array_equal(R[:, t:t + len(a)].T, a):
            return t
    return None


def scal(x):
    a = np.asarray(x, float).ravel(); return float(a[0]) if a.size else 0.0


def one(path):
    sd = sio.loadmat(path, squeeze_me=True, struct_as_record=False)['sentenceData']
    F, M, W = [], [], []
    stats = dict(fix_words=0, onset_miss=0, edge=0)
    for si, s in enumerate(np.atleast_1d(sd)):
        R = np.asarray(s.rawData, float)
        ws = s.word
        if R.ndim != 2 or R.shape[0] != 105 or not isinstance(ws, np.ndarray) or ws.size == 0:
            continue
        sos = butter(4, [0.5, 15], btype='bandpass', fs=500, output='sos')
        if not np.isfinite(R).all() or R.shape[1] <= 30:
            continue
        R_filtered = sosfiltfilt(sos, R, axis=1)
        index = {}
        for t, v in enumerate(R[0]): index.setdefault(float(v), []).append(t)
        af = s.allFixations
        fx = np.atleast_1d(np.asarray(getattr(af, 'x', []), float)) if hasattr(af, 'x') else np.array([])
        fdur = np.atleast_1d(np.asarray(getattr(af, 'duration', []), float)) if hasattr(af, 'duration') else np.array([])
        wb = np.asarray(s.wordbounds, float) if np.size(s.wordbounds) else None
        wl = list(np.atleast_1d(ws))
        for wi, w in enumerate(wl):
            if scal(w.nFixations) <= 0: continue
            segs = seg_list(w)
            if not segs: continue
            stats['fix_words'] += 1
            t0 = onset_of(segs[0], R, index)
            if t0 is None: stats['onset_miss'] += 1; continue
            if t0 - PRE < 0 or t0 + POST > R.shape[1]: stats['edge'] += 1; continue
            ep = R_filtered[:, t0 - PRE:t0 + POST]
            if not np.all(np.isfinite(ep)): stats['edge'] += 1; continue
            ep = ep - ep[:, :PRE].mean(1, keepdims=True)
            F.append(ep.reshape(105, -1, BIN).mean(2).astype(np.float32))      # (105, 14)
            fp = np.atleast_1d(np.asarray(w.fixPositions, float)).astype(int) - 1   # MATLAB is 1-based
            k = fp[0] if fp.size else -1
            sacc_in = fx[k] - fx[k - 1] if 0 < k < len(fx) else 0.0
            sacc_out = fx[k + 1] - fx[k] if 0 <= k < len(fx) - 1 else 0.0
            dur = fdur[k] if 0 <= k < len(fdur) else scal(w.FFD)
            width = (wb[wi, 2] - wb[wi, 0]) if wb is not None and wi < len(wb) else 0.0
            M.append([scal(w.FFD), scal(w.GD), scal(w.TRT), scal(w.nFixations), sacc_in, sacc_out, dur,
                      wi / max(1, len(wl) - 1), wi, width])
            W.append((si, wi, str(w.content)))
    return np.stack(F), np.array(M, np.float32), W, stats


if __name__ == '__main__':
    task, subs = sys.argv[1], sys.argv[2:]
    os.makedirs(f'{ROOT}/frp_matched', exist_ok=True)
    for f in sorted(glob.glob(f'{ROOT}/data/zuco1/{task}/results*_{task}.mat')):
        subj = os.path.basename(f)[7:10]
        if subs and subj not in subs: continue
        F, M, W, st = one(f)
        np.savez_compressed(f'{ROOT}/frp_matched/{task}_{subj}.npz', frp=F, et=M,
                            sent=np.array([w[0] for w in W]), widx=np.array([w[1] for w in W]),
                            word=np.array([w[2] for w in W]))
        print(f'{task} {subj}: epochs={len(F)} {st}', flush=True)
