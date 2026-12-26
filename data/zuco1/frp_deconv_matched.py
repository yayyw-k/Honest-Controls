"""E4b: overlap-corrected FRP (linear deconvolution, after Dimigen & Ehinger 2021).

For each participant, on the continuous EEG of each sentence (rawData, 105 ch, 500 Hz):
  events = all fixations (onset of fixations on words found from the rawEEG segment; onset of fixations off words estimated from neighbouring fixation durations and the mean gap)
         + sentence onset (sample 0)
  predictors (per fixation) = intercept, |incoming saccade dx|, regression or not (dx<0), |dy|   (no word properties, so that the target information is kept)
  time expansion −100 to 600 ms (−50 to +300 samples) → response kernel of each event by least squares (weak ridge)
Corrected epoch: the predicted responses of all events except the first fixation on the target word are removed from the continuous EEG, then epochs are cut as in frp_extract.
→ This removes the response to the next fixation and its saccadic spike (which correlates with word length).

Eye-sensitive channels: the within-participant correlation |r| between the 150–300 ms mean of the uncorrected epoch and the outgoing saccade |dx| is saved per channel (eye_r).
frp_probes.py --drop-eye K removes the top K channels.

Usage: python data/zuco1/frp_deconv_matched.py SR|NR|TSR [subj ...]   → frp_deconv_matched/<task>_<subj>.npz
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import os, sys, glob
import numpy as np, scipy.io as sio, scipy.sparse as sp
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frp_extract import seg_list, onset_of, scal, PRE, POST, BIN

ROOT = str(_paths.WORK/'reading')
L = PRE + POST                       # 350 lag
NPRED = 4                            # intercept, |dx|, regression, |dy|
NEV = NPRED + 1                      # + sentence-onset intercept


def sentence_events(s, R):
    """→ fixations: list of dict(onset, k(index in allFix), word(index or -1)), x, y, dur"""
    af = s.allFixations
    if not hasattr(af, 'x'): return None
    fx = np.atleast_1d(np.asarray(af.x, float)); fy = np.atleast_1d(np.asarray(af.y, float))
    fd = np.atleast_1d(np.asarray(af.duration, float))
    nF = len(fx)
    onset = np.full(nF, np.nan); wordof = np.full(nF, -1)
    index = {}
    for t, v in enumerate(R[0]): index.setdefault(float(v), []).append(t)
    for wi, w in enumerate(np.atleast_1d(s.word)):
        if scal(w.nFixations) <= 0: continue
        segs = seg_list(w)
        fp = np.atleast_1d(np.asarray(w.fixPositions, float)).astype(int) - 1
        for seg, k in zip(segs, fp):
            if not (0 <= k < nF): continue
            t0 = onset_of(seg, R, index)
            if t0 is not None: onset[k] = t0; wordof[k] = wi
    known = ~np.isnan(onset)
    if known.sum() < 2: return None
    # onset of fixations off words: previous onset + duration + mean gap (saccade)
    gaps = [onset[k + 1] - onset[k] - fd[k] for k in range(nF - 1) if known[k] and known[k + 1]]
    gap = float(np.median(gaps)) if gaps else 20.0
    for k in range(nF):
        if not known[k] and k > 0 and not np.isnan(onset[k - 1]):
            onset[k] = onset[k - 1] + fd[k - 1] + gap
    for k in range(nF - 1, -1, -1):           # if the first ones are missing, go backward from the end
        if np.isnan(onset[k]) and k + 1 < nF and not np.isnan(onset[k + 1]):
            onset[k] = onset[k + 1] - gap - fd[k]
    return dict(onset=onset, word=wordof, x=fx, y=fy, dur=fd, measured=known)


def predictors(ev):
    x, y = ev['x'], ev['y']
    dx = np.r_[0, np.diff(x)]; dy = np.r_[0, np.diff(y)]
    return np.stack([np.ones_like(x), np.abs(dx) / 100.0, (dx < 0).astype(float), np.abs(dy) / 100.0], 1)


def design(T, ev):
    """Sparse design matrix (T, NEV*L) for T continuous samples.  Column = lag l of predictor p → p*L + l"""
    rows, cols, vals = [], [], []
    P = predictors(ev)
    lags = np.arange(-PRE, POST)
    for k, t0 in enumerate(ev['onset']):
        if np.isnan(t0): continue
        t = int(round(t0)) + lags; ok = (t >= 0) & (t < T)
        for p in range(NPRED):
            if P[k, p] == 0: continue
            rows.append(t[ok]); cols.append(p * L + np.arange(L)[ok]); vals.append(np.full(ok.sum(), P[k, p]))
    t = np.arange(0, POST); rows.append(t[t < T]); cols.append(NPRED * L + PRE + t[t < T]); vals.append(np.ones((t < T).sum()))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(T, NEV * L))


def event_pred(beta, ev, k, T, P):
    """Predicted response (105, T) of the single event k (fixation), its own window only"""
    t0 = int(round(ev['onset'][k])); lags = np.arange(-PRE, POST); t = t0 + lags; ok = (t >= 0) & (t < T)
    w = sum(P[k, p] * beta[p * L:(p + 1) * L] for p in range(NPRED))      # (L, 105)
    return t[ok], w[ok]


def one(path, lam=1e2):
    sd = np.atleast_1d(sio.loadmat(path, squeeze_me=True, struct_as_record=False)['sentenceData'])
    sents = []
    XtX = np.zeros((NEV * L, NEV * L)); XtY = np.zeros((NEV * L, 105))
    st = dict(fix=0, measured=0)
    for si, s in enumerate(sd):
        R = np.asarray(s.rawData, float)
        if R.ndim != 2 or R.shape[0] != 105 or not isinstance(s.word, np.ndarray) or s.word.size == 0: continue
        if not np.all(np.isfinite(R)): continue
        ev = sentence_events(s, R)
        if ev is None: continue
        if R.shape[1] <= 30: continue
        sos = butter(4, [0.5, 15], btype='bandpass', fs=500, output='sos')
        R = sosfiltfilt(sos, R, axis=1)
        X = design(R.shape[1], ev)
        XtX += (X.T @ X).toarray(); XtY += X.T @ R.T
        st['fix'] += len(ev['onset']); st['measured'] += int(ev['measured'].sum())
        sents.append((si, s, R, ev))
    beta = np.linalg.solve(XtX + lam * np.eye(len(XtX)), XtY)               # (NEV*L, 105)
    F, Fraw, M, W, out_dx = [], [], [], [], []
    for si, s, R, ev in sents:
        T = R.shape[1]; P = predictors(ev)
        full = (design(T, ev) @ beta).T                                      # prediction of all events (105, T)
        wl = list(np.atleast_1d(s.word))
        wb = np.asarray(s.wordbounds, float) if np.size(s.wordbounds) else None
        for wi, w in enumerate(wl):
            if scal(w.nFixations) <= 0: continue
            fp = np.atleast_1d(np.asarray(w.fixPositions, float)).astype(int) - 1
            if not fp.size: continue
            k = fp[0]
            if not (0 <= k < len(ev['onset'])) or not ev['measured'][k]: continue
            t0 = int(ev['onset'][k])
            if t0 - PRE < 0 or t0 + POST > T: continue
            tt, wk = event_pred(beta, ev, k, T, P)
            own = np.zeros((105, T)); own[:, tt] = wk.T
            corr = R - (full - own)                                          # remove everything except the target fixation
            for arr, dst in ((corr, F), (R, Fraw)):
                ep = arr[:, t0 - PRE:t0 + POST]; ep = ep - ep[:, :PRE].mean(1, keepdims=True)
                dst.append(ep.reshape(105, -1, BIN).mean(2).astype(np.float32))
            x = ev['x']; fd = ev['dur']
            sacc_in = x[k] - x[k - 1] if k > 0 else 0.0
            sacc_out = x[k + 1] - x[k] if k < len(x) - 1 else 0.0
            width = (wb[wi, 2] - wb[wi, 0]) if wb is not None and wi < len(wb) else 0.0
            M.append([scal(w.FFD), scal(w.GD), scal(w.TRT), scal(w.nFixations), sacc_in, sacc_out, fd[k],
                      wi / max(1, len(wl) - 1), wi, width])
            W.append((si, wi, str(w.content)))
    F = np.stack(F); Fraw = np.stack(Fraw); M = np.array(M, np.float32)
    # eye-sensitive channels: uncorrected 150–300 ms (bins 5–7) mean vs |outgoing saccade|
    a = Fraw[:, :, 5:8].mean(2); b = np.abs(M[:, 5])
    a = (a - a.mean(0)) / (a.std(0) + 1e-8); b = (b - b.mean()) / (b.std() + 1e-8)
    eye_r = np.abs((a * b[:, None]).mean(0))
    return F, M, W, eye_r, beta, st


if __name__ == '__main__':
    task, subs = sys.argv[1], sys.argv[2:]
    os.makedirs(f'{ROOT}/frp_deconv_matched', exist_ok=True)
    for f in sorted(glob.glob(f'{ROOT}/data/zuco1/{task}/results*_{task}.mat')):
        subj = os.path.basename(f)[7:10]
        if subs and subj not in subs: continue
        F, M, W, eye_r, beta, st = one(f)
        np.savez_compressed(f'{ROOT}/frp_deconv_matched/{task}_{subj}.npz', frp=F, et=M, eye_r=eye_r,
                            sent=np.array([w[0] for w in W]), widx=np.array([w[1] for w in W]),
                            word=np.array([w[2] for w in W]), kernel_intercept=beta[:L].astype(np.float32))
        print(f'{task} {subj}: epochs={len(F)} fix={st["fix"]} measured={st["measured"]} '
              f'eye_r top5={np.round(np.sort(eye_r)[-5:], 3).tolist()}', flush=True)
