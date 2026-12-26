"""Does the EEG carry sentence- or word-specific information?  Three probes that need no generator.

A. xsub  : sentence identification across participants.  Among the templates averaged over the other participants,
           is participant i's EEG of sentence s closest to that of s?  (no language model, no training: is there a stimulus-locked signal?)
B. sem   : ridge from EEG to sentence embeddings (MiniLM), retrieval among held-out sentences.
C. word  : word EEG → word length, frequency, embedding retrieval.  A sentence stays in one fold (GroupKFold).

Confound controls (all probes)
  len   : candidates limited to sentences within ±1 word (rules out success from length alone)
  near  : candidates limited to ±K sentences in presentation order (rules out success from slow drift)
  detr  : drift removed by subtracting a moving average over sentence order, per participant and feature
  ET    : the same probe with eye-tracking scalars only: does EEG hold more than reading behaviour?
  perm  : null distribution from shuffled training pairs (B, C) or shuffled labels (A)

Usage: python probes/ocular/probes.py xsub|sem|word [--task SR] [--feat mean|wTRT|wGD|wFFD] [--perm 200]
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import os, sys, glob, pickle, argparse, json
import numpy as np

ROOT = str(_paths.WORK/'reading')
MEAS = {'wFFD': 0, 'wGD': 1, 'wTRT': 2}
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- data
def load(task):
    subj = {}
    for f in sorted(glob.glob(f'{ROOT}/features/{task}_*.pkl')):
        subj[os.path.basename(f)[len(task) + 1:-4]] = pickle.load(open(f, 'rb'))
    return subj


def sent_feat(s, feat):
    """One sentence → (EEG vector or None, ET vector)"""
    ws = s['words']
    fx = [w for w in ws if w['eeg'] is not None]
    et = np.array([len(ws), len(fx), sum(w['TRT'] for w in ws), sum(w['nfix'] for w in ws),
                   np.mean([w['GD'] for w in fx]) if fx else 0, np.mean([w['FFD'] for w in fx]) if fx else 0])
    if feat == 'mean':
        e = None if s['mean'] is None else s['mean'].ravel()
    else:
        e = np.mean([w['eeg'][MEAS[feat]].ravel() for w in fx], 0) if len(fx) >= 2 else None
    return e, et


def sentence_matrix(subj, feat):
    """→ X[subj, sent, d] (NaN = missing), ET[subj, sent, 6], texts, nwords
    Sentences are matched by text to the presentation order of the first participant (in TSR, ZKB has another order from number 314)."""
    names = list(subj)
    def keys(d):
        seen = {}; out = []
        for x in d:
            seen[x['text']] = seen.get(x['text'], 0) + 1; out.append((x['text'], seen[x['text']]))
        return out
    ref = keys(subj[names[0]])
    pos = {k: j for j, k in enumerate(ref)}
    texts = [k[0] for k in ref]
    S = len(texts)
    X = ET = None
    for i, n in enumerate(names):
        for k, s in zip(keys(subj[n]), subj[n]):
            j = pos.get(k)
            if j is None or not s['words']: continue
            e, et = sent_feat(s, feat)
            if e is not None and not np.all(np.isfinite(e)): e = None
            if X is None and e is not None:
                X = np.full((len(names), S, e.size), np.nan, np.float32)
            if ET is None:
                ET = np.full((len(names), S, et.size), np.nan, np.float32)
            if e is not None: X[i, j] = e
            ET[i, j] = et
    nw = np.array([len(t.split()) for t in texts])
    return names, X, ET, texts, nw


def normalize(X, log=True, detrend=0):
    """z-score per participant and feature (+ optional: remove the moving average over sentence order)"""
    X = X.copy()
    if log:
        X = np.log(np.clip(X, 1e-6, None))
    for i in range(X.shape[0]):
        x = X[i]
        if detrend:
            ok = ~np.isnan(x[:, 0])
            idx = np.where(ok)[0]
            k = detrend
            cs = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x[idx]]), 0)
            n = len(idx)
            lo = np.clip(np.arange(n) - k, 0, n); hi = np.clip(np.arange(n) + k + 1, 0, n)
            x[idx] = x[idx] - (cs[hi] - cs[lo]) / (hi - lo)[:, None]
        mu = np.nanmean(x, 0); sd = np.nanstd(x, 0) + 1e-8
        X[i] = (x - mu) / sd
    return X


def pools(nw, S, near):
    """Candidate sets: all / len (±1 word) / near (presentation order ±near)"""
    P = {'all': [np.arange(S)] * S,
         'len': [np.where(np.abs(nw - nw[s]) <= 1)[0] for s in range(S)],
         'near': [np.arange(max(0, s - near), min(S, s + near + 1)) for s in range(S)]}
    return P


def rank_eval(sim, valid, P):
    """sim[q, c] is the similarity, correct when c==q.  Top-1, top-5, mean percentile and expected chance per pool."""
    out = {}
    for name, pool in P.items():
        t1 = t5 = pct = ch1 = ch5 = n = 0
        for q in range(sim.shape[0]):
            if not valid[q]: continue
            c = pool[q][valid[pool[q]]]
            if len(c) < 3: continue
            r = np.sum(sim[q, c] > sim[q, q])          # number of candidates above the correct one
            t1 += r == 0; t5 += r < 5; pct += 1 - r / (len(c) - 1)
            ch1 += 1 / len(c); ch5 += min(5, len(c)) / len(c); n += 1
        out[name] = dict(n=n, top1=t1 / n, top5=t5 / n, pct=pct / n, chance1=ch1 / n, chance5=ch5 / n)
    return out


def corr_rows(A, B):
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-8; B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-8
    return A @ B.T


# ---------------------------------------------------------------- A. identification across participants
def xsub(subj, feat, detrend, near, nperm):
    names, X, ET, texts, nw = sentence_matrix(subj, feat)
    res = {}
    for kind, M, log in [('EEG', X, True), ('ET', ET, False)]:
        Z = normalize(M, log=log, detrend=detrend)
        Z = np.nan_to_num(Z, nan=np.nan)
        P = pools(nw, Z.shape[1], near)
        per = []
        null = []
        for i in range(len(names)):
            others = np.delete(Z, i, 0)
            tmpl = np.nanmean(others, 0)
            valid = ~np.isnan(Z[i, :, 0]) & ~np.isnan(tmpl[:, 0])
            q = np.nan_to_num(Z[i]); t = np.nan_to_num(tmpl)
            sim = corr_rows(q, t) if kind == 'EEG' else -((q[:, None] - t[None]) ** 2).sum(-1)
            per.append(rank_eval(sim, valid, P))
            for _ in range(nperm // len(names) + 1):          # null: shuffle the sentence labels of the templates
                pi = rng.permutation(Z.shape[1])
                null.append(rank_eval(sim[:, pi], valid & valid[pi], {'all': P['all']})['all']['pct'])
        agg = {p: {k: float(np.mean([r[p][k] for r in per])) for k in per[0][p]} for p in P}
        agg['perm_pct_null_mean'] = float(np.mean(null)); agg['perm_pct_null_p95'] = float(np.percentile(null, 95))
        agg['per_subject_top1_all'] = {n: per[i]['all']['top1'] for i, n in enumerate(names)}
        res[kind] = agg
    return res


# ---------------------------------------------------------------- B. retrieval of semantic embeddings
def embed(texts):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    return m.encode(texts, normalize_embeddings=True, batch_size=64)


class SVDRidge:
    """SVD of X once, then a cheap ridge solution for every new Y (permutation).
    alpha is chosen by GCV for each Y (true and shuffled pairs go through the same procedure)."""
    ALPHAS = np.logspace(-1, 6, 15)

    def __init__(self, Xtr):
        self.mx = Xtr.mean(0); self.n = len(Xtr)
        self.U, self.s, Vt = np.linalg.svd(Xtr - self.mx, full_matrices=False)
        self.V = Vt.T

    def predict(self, Ytr, Xte):
        my = Ytr.mean(0); Yc = Ytr - my; UtY = self.U.T @ Yc
        s2 = self.s ** 2; best = None
        yy = (Yc ** 2).sum(); q = (UtY ** 2).sum(1)                       # U is orthonormal → residual sum of squares in closed form
        for a in self.ALPHAS:
            d = s2 / (s2 + a)
            rss = yy - np.sum((2 * d - d ** 2) * q)                       # = ||Yc − U diag(d) UᵀYc||²
            g = self.n * rss / (self.n - d.sum()) ** 2
            if best is None or g < best[0]: best = (g, a)
        a = best[1]
        W = self.V @ ((self.s / (self.s ** 2 + a))[:, None] * UtY)
        return (Xte - self.mx) @ W + my


def sem(subj, feat, detrend, near, nperm, folds=10):
    names, X, ET, texts, nw = sentence_matrix(subj, feat)
    E = embed(texts)
    res = {}
    for kind, M, log in [('EEG', X, True), ('ET', ET, False), ('EEG+ET', None, None)]:
        if kind == 'EEG+ET':
            A = np.nanmean(normalize(X, True, detrend), 0); B = np.nanmean(normalize(ET, False, detrend), 0)
            F = np.concatenate([A, B], 1)
        else:
            F = np.nanmean(normalize(M, log, detrend), 0)          # mean over participants (one vector per sentence)
        valid = ~np.isnan(F).any(1)
        F = np.nan_to_num(F)
        S = len(texts)
        # block folds: consecutive sentences share a fold (so that drift between neighbours does not leak from train to test)
        fold = (np.arange(S) * folds) // S

        models = [SVDRidge(F[(fold != k) & valid]) for k in range(folds)]

        def run(perm):
            pred = np.zeros_like(E)
            for k in range(folds):
                tr = (fold != k) & valid; te = fold == k
                Ytr = E[tr] if perm is None else E[tr][perm[k]]
                pred[te] = models[k].predict(Ytr, F[te])
            return pred

        P = pools(nw, S, near)
        pred = run(None)
        Em = E.mean(0)          # subtract the mean embedding (otherwise the common part sets the ranking, whatever the query)
        sim = corr_rows(pred - Em, E - Em)
        # retrieval only among candidates of the same fold (all held out)
        Pf = {n: [c[fold[c] == fold[q]] for q, c in enumerate(pool)] for n, pool in P.items()}
        out = rank_eval(sim, valid, Pf)
        null = []
        for _ in range(nperm):
            perm = [rng.permutation(((fold != k) & valid).sum()) for k in range(folds)]
            null.append(rank_eval(corr_rows(run(perm) - Em, E - Em), valid, {'all': Pf['all']})['all']['pct'])
        out['perm_pct_null_mean'] = float(np.mean(null)) if null else None
        out['perm_pct_null_p95'] = float(np.percentile(null, 95)) if null else None
        out['perm_p'] = float((np.sum(np.array(null) >= out['all']['pct']) + 1) / (len(null) + 1)) if null else None
        res[kind] = out
    return res


# ---------------------------------------------------------------- C. word probe
def word(subj, feat, nperm, folds=5):
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import r2_score, roc_auc_score
    from wordfreq import zipf_frequency
    rows = []; nan_drop = [0]
    for n, d in subj.items():
        for si, s in enumerate(d):
            for w in s['words']:
                if w['eeg'] is None: continue
                if not np.all(np.isfinite(w['eeg'][MEAS[feat]])): nan_drop[0] += 1; continue
                tok = ''.join(ch for ch in w['w'].lower() if ch.isalpha())
                if not tok: continue
                rows.append((n, si, tok, w['eeg'][MEAS[feat]].ravel(), [w['nfix'], w['FFD'], w['GD'], w['TRT']]))
    names = sorted(subj)
    Xe = np.log(np.clip(np.stack([r[3] for r in rows]), 1e-6, None))
    Xt = np.array([r[4] for r in rows], float)
    sub = np.array([names.index(r[0]) for r in rows]); grp = np.array([r[1] for r in rows])
    for i in range(len(names)):                                  # z-score per participant
        m = sub == i
        for M in (Xe, Xt):
            M[m] = (M[m] - M[m].mean(0)) / (M[m].std(0) + 1e-8)
    toks = [r[2] for r in rows]
    y_len = np.array([len(t) for t in toks], float)
    y_frq = np.array([zipf_frequency(t, 'en') for t in toks])
    FUNC = set('a an the of in on at to for and or but is are was were be been by with as from that this it its he she they his her their which who not'.split())
    y_fun = np.array([t in FUNC for t in toks])
    splits = list(GroupKFold(folds).split(Xe, y_len, grp))
    res = {'n_words': len(rows), 'nan_dropped': nan_drop[0]}
    for kind, F in [('EEG', Xe), ('ET', Xt), ('EEG+ET', np.hstack([Xe, Xt]))]:
        models = [SVDRidge(F[tr]) for tr, _ in splits]

        def cv(yy):
            p = np.zeros_like(yy)
            for m, (tr, te) in zip(models, splits):
                p[te] = m.predict(yy[tr][:, None], F[te])[:, 0]
            return p
        r = {}
        for tgt, y in [('length', y_len), ('zipf_freq', y_frq)]:
            r2 = r2_score(y, cv(y))
            null = [r2_score(yp, cv(yp)) for yp in (rng.permutation(y) for _ in range(nperm))]
            r[tgt] = dict(r2=float(r2), null_p95=float(np.percentile(null, 95)) if null else None)
        yf = y_fun.astype(float)
        auc = roc_auc_score(y_fun, cv(yf))
        null = [roc_auc_score(yp, cv(yp.astype(float))) for yp in (rng.permutation(y_fun) for _ in range(nperm))]
        r['function_word_auc'] = dict(auc=float(auc), null_p95=float(np.percentile(null, 95)) if null else None)
        res[kind] = r
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('probe', choices=['xsub', 'sem', 'word'])
    ap.add_argument('--task', default='SR')
    ap.add_argument('--feat', default='mean')
    ap.add_argument('--detrend', type=int, default=0, help='half-width of the moving average (sentences), 0 = off')
    ap.add_argument('--near', type=int, default=10)
    ap.add_argument('--perm', type=int, default=100)
    a = ap.parse_args()
    subj = load(a.task)
    assert subj, f'features/{a.task}_*.pkl not found; run extract.py first'
    f = {'xsub': lambda: xsub(subj, a.feat, a.detrend, a.near, a.perm),
         'sem': lambda: sem(subj, a.feat, a.detrend, a.near, a.perm),
         'word': lambda: word(subj, a.feat if a.feat != 'mean' else 'wTRT', a.perm)}[a.probe]
    res = dict(args=vars(a), subjects=sorted(subj), result=f())
    os.makedirs(f'{ROOT}/results', exist_ok=True)
    tag = f'{a.probe}_{a.task}_{a.feat}_d{a.detrend}'
    json.dump(res, open(f'{ROOT}/results/{tag}.json', 'w'), indent=1)
    print(json.dumps(res['result'], indent=1)[:6000])
    print('RESULT saved', tag)
