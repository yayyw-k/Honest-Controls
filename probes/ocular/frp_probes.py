"""Can word information be read from FRPs (fixation-locked time-domain EEG)?

1. word   : linear prediction of word length, frequency (zipf), GPT-2 surprisal and function word or not (GroupKFold, a sentence stays in one fold).
            EEG alone / ET alone / ET + EEG (EEG fitted to the residual left by ET) → ΔR² = what EEG adds to eye movements.
2. time   : decoding per 50 ms bin (EEG only): does information appear at plausible times (visual ~100–200 ms, N400 ~300–500 ms)?
3. xword  : word identification across participants.  Among the words of the same sentence, is the FRP of participant i
            closest to the other participants' mean FRP of the same word (no training)?

ET features: FFD, GD, TRT, nFix, x amplitude of incoming and outgoing saccade, first fixation duration, relative position in the sentence
         (on-screen width and absolute position are stimulus properties and left out).

Usage: python probes/ocular/frp_probes.py --task SR [--perm 20]
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import os, sys, glob, pickle, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probes import SVDRidge, rank_eval, corr_rows

ROOT = str(_paths.WORK/'reading')
ET_COLS = [0, 1, 2, 3, 4, 5, 6, 7]
FUNC = set('a an the of in on at to for and or but is are was were be been by with as from that this it its '
           'he she they his her their which who not'.split())
rng = np.random.default_rng(0)


def surprisal_table(task):
    """(sentence text, word index) → GPT-2 surprisal (bits).  Cached."""
    cache = f'{ROOT}/frp/surprisal_{task}.pkl'
    if os.path.exists(cache): return pickle.load(open(cache, 'rb'))
    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained('gpt2'); lm = GPT2LMHeadModel.from_pretrained('gpt2').eval()
    sents = {}
    for f in sorted(glob.glob(f'{ROOT}/features/{task}_*.pkl')):
        for s in pickle.load(open(f, 'rb')):
            if s['words'] and s['text'] not in sents: sents[s['text']] = [w['w'] for w in s['words']]
    tab = {}
    with torch.no_grad():
        for text, words in sents.items():
            ids = [tok.bos_token_id]; owner = [-1]
            for i, w in enumerate(words):
                t = tok.encode((' ' if i else '') + w); ids += t; owner += [i] * len(t)
            ids = torch.tensor(ids)[None]
            lp = torch.log_softmax(lm(ids).logits[0, :-1], -1)
            nll = -lp[torch.arange(ids.shape[1] - 1), ids[0, 1:]] / np.log(2)
            sp = np.zeros(len(words))
            for o, v in zip(owner[1:], nll.numpy()): sp[o] += v
            for i, v in enumerate(sp): tab[(text, i)] = float(v)
    pickle.dump(tab, open(cache, 'wb'))
    return tab


def load(task, src='frp', drop_eye=0):
    from wordfreq import zipf_frequency
    sp = surprisal_table(task)
    X, E, rows = [], [], []
    for f in sorted(glob.glob(f'{ROOT}/{src}/{task}_*.npz')):
        subj = os.path.basename(f)[len(task) + 1:-4]
        d = np.load(f)
        texts = [s['text'] for s in pickle.load(open(f'{ROOT}/features/{task}_{subj}.pkl', 'rb'))]
        fr = d['frp']
        if drop_eye > 0:                                          # drop each participant's most eye-sensitive channels (frp_deconv only)
            keep = np.argsort(d['eye_r'])[:105 - drop_eye]; keep.sort()
            fr = fr[:, keep]
        elif drop_eye < 0:                                        # control: drop the same number of channels at random (fixed seed per participant)
            r = np.random.default_rng(abs(hash(subj)) % 2**32)
            keep = np.sort(r.permutation(105)[:105 + drop_eye]); fr = fr[:, keep]
        x = fr.reshape(len(fr), -1).astype(np.float64)
        e = d['et'][:, ET_COLS].astype(np.float64)
        x = (x - x.mean(0)) / (x.std(0) + 1e-8)                  # z-score per participant
        e = (e - e.mean(0)) / (e.std(0) + 1e-8)
        X.append(x); E.append(e)
        for si, wi, w in zip(d['sent'], d['widx'], d['word']):
            tk = ''.join(c for c in str(w).lower() if c.isalpha())
            rows.append((subj, texts[si], int(wi), tk, sp.get((texts[si], int(wi)), np.nan)))
    X = np.vstack(X); E = np.vstack(E)
    subj = np.array([r[0] for r in rows]); sent = np.array([r[1] for r in rows]); widx = np.array([r[2] for r in rows])
    tok = [r[3] for r in rows]
    y = {'length': np.array([len(t) for t in tok], float),
         'zipf': np.array([zipf_frequency(t, 'en') if t else 0 for t in tok]),
         'surprisal': np.array([r[4] for r in rows]),
         'function': np.array([t in FUNC for t in tok])}
    ok = np.array([bool(t) for t in tok]) & np.isfinite(y['surprisal'])
    return X[ok], E[ok], subj[ok], sent[ok], widx[ok], {k: v[ok] for k, v in y.items()}


def cv_pred(F, y, splits, models=None):
    models = models or [SVDRidge(F[tr]) for tr, _ in splits]
    p = np.zeros(len(y))
    for m, (tr, te) in zip(models, splits):
        p[te] = m.predict(y[tr][:, None], F[te])[:, 0]
    return p, models


def score(name, y, p):
    from sklearn.metrics import r2_score, roc_auc_score
    return roc_auc_score(y, p) if name == 'function' else r2_score(y, p)


def word_probe(X, E, sent, Y, nperm, folds=5):
    from sklearn.model_selection import GroupKFold
    splits = list(GroupKFold(folds).split(X, groups=sent))
    mX = [SVDRidge(X[tr]) for tr, _ in splits]; mE = [SVDRidge(E[tr]) for tr, _ in splits]
    out = {}
    for name, y in Y.items():
        yy = y.astype(float)
        pe, _ = cv_pred(X, yy, splits, mX)
        pt, _ = cv_pred(E, yy, splits, mE)
        # fit ET first, then EEG to the training residual (ET has 8 dimensions, so overfitting on the training part is negligible)
        pc = np.zeros(len(yy))
        for m_e, m_x, (tr, te) in zip(mE, mX, splits):
            fit_tr = m_e.predict(yy[tr][:, None], E[tr])[:, 0]
            pc[te] = m_e.predict(yy[tr][:, None], E[te])[:, 0] + m_x.predict((yy[tr] - fit_tr)[:, None], X[te])[:, 0]
        null = [score(name, yp, cv_pred(X, yp.astype(float), splits, mX)[0])
                for yp in (rng.permutation(y) for _ in range(nperm))]
        out[name] = dict(EEG=score(name, y, pe), ET=score(name, y, pt), ET_plus_EEG=score(name, y, pc),
                         EEG_null_p95=float(np.percentile(null, 95)) if null else None)
        out[name]['delta_over_ET'] = out[name]['ET_plus_EEG'] - out[name]['ET']
        print(name, {k: round(v, 4) for k, v in out[name].items() if v is not None}, flush=True)
    return out, splits


def time_probe(X, sent, Y, splits, nbins=14):
    Xb = X.reshape(len(X), -1, nbins)
    out = {}
    for name in ('length', 'surprisal', 'function', 'zipf'):
        y = Y[name]; sc = []
        for b in range(nbins):
            F = Xb[:, :, b]
            sc.append(float(score(name, y, cv_pred(F, y.astype(float), splits)[0])))
        out[name] = sc
        print('time', name, np.round(sc, 4).tolist(), flush=True)
    return out


TAUS = np.logspace(-2.5, 0.5, 13)


def nce_bits(sims):
    """Retrieval-based lower bound on mutual information (InfoNCE): log2|C| − CE(correct) per query.
    sims: list of (similarity vector, index of the correct one).  Temperature τ is the grid maximum (one parameter, tens of thousands of queries, so the optimistic bias is small).
    Queries with the same number of candidates are computed together as arrays."""
    groups = {}
    for v, a in sims:
        groups.setdefault(len(v), ([], []))
        groups[len(v)][0].append(v); groups[len(v)][1].append(a)
    G = [(np.stack(vs), np.array(as_)) for vs, as_ in groups.values()]
    n = sum(len(a) for _, a in G); best = -np.inf
    for tau in TAUS:
        tot = 0.0
        for V, A in G:
            Z = V / tau; Z = Z - Z.max(1, keepdims=True)
            lse = np.log(np.exp(Z).sum(1))
            tot += np.sum(np.log2(V.shape[1]) + (Z[np.arange(len(A)), A] - lse) / np.log(2))
        best = max(best, tot / n)
    return float(best)


def xword(X, E, subj, sent, widx):
    """Word identification across participants (candidates within the sentence).  The same for ET."""
    key = np.array([f'{s}\x00{w}' for s, w in zip(sent, widx)])
    subs = sorted(set(subj)); res = {}
    for kind, M in (('EEG', X), ('ET', E)):
        pct = []; t1 = []; ch = []; sims = []
        for s_i in subs:
            me = subj == s_i
            # template: mean of the same word over the other participants
            oth = ~me
            uk, inv = np.unique(key[oth], return_inverse=True)
            T = np.zeros((len(uk), M.shape[1])); np.add.at(T, inv, M[oth]); T /= np.bincount(inv)[:, None]
            tix = {k: i for i, k in enumerate(uk)}
            qi = np.where(me)[0]
            by_sent = {}
            for q in qi:
                if key[q] in tix: by_sent.setdefault(sent[q], []).append(q)
            for s, qs in by_sent.items():
                if len(qs) < 3: continue
                Q = M[qs]; C = T[[tix[key[q]] for q in qs]]
                sim = corr_rows(Q, C) if kind == 'EEG' else -((Q[:, None] - C[None]) ** 2).sum(-1) / Q.shape[1]
                for a in range(len(qs)):
                    sims.append((sim[a], a))
                    r = np.sum(sim[a] > sim[a, a])
                    pct.append(1 - r / (len(qs) - 1)); t1.append(r == 0); ch.append(1 / len(qs))
        res[kind] = dict(n=len(pct), pct=float(np.mean(pct)), top1=float(np.mean(t1)), chance1=float(np.mean(ch)),
                         bits_per_word=nce_bits(sims), log2_pool=float(np.mean([np.log2(len(v)) for v, _ in sims])))
        print('xword', kind, res[kind], flush=True)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--task', default='SR'); ap.add_argument('--perm', type=int, default=20)
    ap.add_argument('--src', default='frp', choices=['frp', 'frp_deconv'])
    ap.add_argument('--drop-eye', type=int, default=0)
    a = ap.parse_args()
    X, E, subj, sent, widx, Y = load(a.task, a.src, a.drop_eye)
    print(f'{a.task}: epochs={len(X)} subjects={len(set(subj))} sentences={len(set(sent))}', flush=True)
    w, splits = word_probe(X, E, sent, Y, a.perm)
    t = time_probe(X, sent, Y, splits)
    x = xword(X, E, subj, sent, widx)
    json.dump(dict(args=vars(a), n=len(X), word=w, time=t, xword=x,
                   time_bins_ms=[-100 + 50 * i for i in range(14)]),
              open(f'{ROOT}/results/{a.src}_{a.task}_eye{a.drop_eye}.json', 'w'), indent=1)
    print(f'RESULT saved {a.src}_{a.task}_eye{a.drop_eye}')
