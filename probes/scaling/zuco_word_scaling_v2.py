#!/usr/bin/env python3
"""ZuCo SR learned word retrieval data-scaling CONTROLLED PILOT.

This is an EEG word retrieval probe, NOT EEG-to-Text generation or the
cross-subject reference InfoNCE measurement.

Train sizes: 32/80/160/320 of 320 sentences. Fixed test: 80 sentences.
Within each repeat, same test queries and candidate vocabulary at all fractions.
Controls: sentence/subject-matched EEG shuffle (test and train), training-word
frequency prior, chance. No held-out temperature fit: raw logits T=1, report
relative-log-loss bits/query as an UNCALIBRATED score, not validated MI.
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import argparse
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

FRACTIONS = (0.10, 0.25, 0.50, 1.00)


def matched_shuffle_indices(indices, subjects, sentences, rng):
    """Permutation inside each (subject,sentence), keep singleton unchanged.

    This retains subject and sentence identity while disrupting word-level pairing.
    """
    indices = np.asarray(indices, dtype=np.int64)
    out = indices.copy()
    groups = defaultdict(list)
    for pos, idx in enumerate(indices):
        groups[(str(subjects[idx]), int(sentences[idx]))].append(pos)
    for positions in groups.values():
        if len(positions) > 1:
            k = int(rng.integers(1, len(positions)))
            out[positions] = indices[np.roll(positions, k)]
    return out


def stable_logsoftmax(z):
    z = z.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def evaluate(scores, ix_test, group_idxs, candidates, words, vocab, class_counts):
    """Evaluate fixed-query, fixed-candidate within-sentence retrieval."""
    ixpos = {int(ix): i for i, ix in enumerate(ix_test)}
    real_bits, acc, chance, mrr = [], [], [], []
    prior_bits, prior_acc = [], []
    for s, indices in group_idxs.items():
        cs = candidates[s]
        targets = np.array([np.where(cs == vocab[str(words[i])])[0][0] for i in indices])
        logp = stable_logsoftmax(scores[[ixpos[int(i)] for i in indices]][:, cs])
        pr = class_counts[cs].astype(np.float64) + 1.0  # Laplace smoothing
        pr = pr / pr.sum()
        lpprior = np.log2(pr)
        rows = np.arange(len(indices))
        n = len(cs)
        real_bits.extend((np.log2(n) + logp[rows, targets]/np.log(2)).tolist())
        acc.extend((logp.argmax(axis=1) == targets).astype(float).tolist())
        chance.extend([1/n] * len(indices))
        ranks = 1 + (logp > logp[rows, targets][:, None]).sum(axis=1)
        mrr.extend((1/ranks).tolist())
        prior_bits.extend((np.log2(n) + lpprior[targets]).tolist())
        prior_acc.extend((pr.argmax() == targets).astype(float).tolist())
    return dict(bits_per_query=float(np.mean(real_bits)),
                top1=float(np.mean(acc)),
                mrr=float(np.mean(mrr)),
                chance_top1=float(np.mean(chance)),
                prior_bits_per_query=float(np.mean(prior_bits)),
                prior_top1=float(np.mean(prior_acc)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default=str(_paths.WORK/'reading'))
    p.add_argument('--out', default=None)
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=43)
    args = p.parse_args()

    import torch
    from torch import nn
    root = Path(args.root)
    out = Path(args.out) if args.out else root/'scaling_results'/'word_identity_learned_v2'
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted((root/'frp').glob('SR_*.npz'))
    if not paths:
        raise RuntimeError('No files found in frp/SR_*.npz')

    xx, ss, ww, uu = [], [], [], []
    for path in paths:
        with np.load(path) as d:
            x = d['frp'].reshape(len(d['frp']), -1).astype('float32')
            s = d['sent'].astype('int32')
            w = np.array([str(z).lower().strip() for z in d['word']], dtype=object)
        if not (len(x) == len(s) == len(w)):
            raise ValueError(f'Length mismatch: {path}')
        xx.append(x); ss.append(s); ww.append(w)
        uu.extend([path.stem]*len(x))
    X = np.concatenate(xx)
    sent = np.concatenate(ss)
    word = np.concatenate(ww)
    subj = np.asarray(uu)
    uniq = np.unique(sent)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(uniq)
    n_test = round(len(uniq)*0.2)
    test_sents = set(map(int, perm[:n_test]))
    pool = np.array(perm[n_test:], dtype=int)
    test_mask = np.isin(sent, list(test_sents))
    trainmask = ~test_mask
    fixed_test_rows = np.where(test_mask)[0]

    # Each subject is normalized using *training-pool* EEG statistics only.
    # Identical across fractions, but may transfer unlabeled distribution stats
    # from 320 training sentences into small-data fractions (declared caveat).
    for sub in np.unique(subj):
        tr = np.where(trainmask & (subj == sub))[0]
        ii = np.where(subj == sub)[0]
        mu = X[tr].mean(0); sd = X[tr].std(0)
        X[ii] = (X[ii]-mu)/(sd+1e-5)
    X = np.clip(X, -10, 10)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    print(f'{len(paths)} subjects; {len(uniq)} sentences; {len(pool)} training pool; {len(test_sents)} fixed test sentences; device={device}', flush=True)

    all_rows = []
    for rep in range(args.repeats):
        order = np.random.default_rng(args.seed+1000+rep).permutation(pool)
        first = set(map(int, order[:max(1, round(.1*len(pool)))]))
        common_vocab = sorted(set(map(str, word[trainmask & np.isin(sent, list(first))])))
        vocab = {w:i for i,w in enumerate(common_vocab)}
        test_groups = defaultdict(list)
        for i in fixed_test_rows:
            if str(word[i]) in vocab:
                test_groups[int(sent[i])].append(int(i))
        test_groups = {s:np.asarray(ix, dtype=np.int64) for s,ix in test_groups.items()
                       if len(set(map(str, word[ix]))) >= 3}
        ix_test = np.concatenate(list(test_groups.values())) if test_groups else np.array([], dtype=np.int64)
        if len(ix_test) == 0:
            raise RuntimeError('No test queries after vocabulary coverage filtering')
        candidates = {s:np.array(sorted(set(vocab[str(word[i])] for i in ix)),dtype=np.int64)
                      for s,ix in test_groups.items()}
        # TEST SHUFFLE: within each subject AND sentence, deterministic, same across fractions.
        shuffled_test = matched_shuffle_indices(ix_test, subj, sent, np.random.default_rng(args.seed+20000+rep))
        test_swap_rate = float(np.mean(shuffled_test != ix_test))
        test_label_swap_rate = float(np.mean(word[shuffled_test] != word[ix_test]))
        print(f'Repeat {rep+1}: vocab={len(vocab)}; evaluated={len(ix_test)} EEG instances; {len(test_groups)} sentences; test word-label swaps={test_label_swap_rate:.1%}', flush=True)
        for fraction in FRACTIONS:
            n = round(fraction*len(pool))
            selected = set(map(int, order[:n]))
            ids = np.where(trainmask & np.isin(sent,list(selected)) & np.isin(word,common_vocab))[0]
            y = np.array([vocab[str(w)] for w in word[ids]],dtype=np.int64)
            counts = np.bincount(y, minlength=len(vocab))
            # TRAIN SHUFFLE: matching subject+sentence for each training sample.
            shuffled_train = matched_shuffle_indices(ids, subj, sent,
                                                      np.random.default_rng(args.seed+100000+rep*100+int(fraction*100)))
            train_word_swap_rate = float(np.mean(word[shuffled_train] != word[ids]))

            def fit_model(train_x, model_seed):
                torch.manual_seed(model_seed)
                model = nn.Sequential(nn.Linear(X.shape[1],256),nn.ReLU(),nn.Dropout(.25),
                                      nn.Linear(256,len(vocab))).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.01)
                tensor_x = torch.from_numpy(train_x)
                tensor_y = torch.from_numpy(y)
                generator = torch.Generator().manual_seed(model_seed)
                loader = torch.utils.data.DataLoader(
                    torch.utils.data.TensorDataset(tensor_x,tensor_y),
                    batch_size=args.batch_size,shuffle=True,generator=generator)
                model.train()
                for _ in range(args.epochs):
                    for xb,yb in loader:
                        xb=xb.to(device); yb=yb.to(device)
                        opt.zero_grad(set_to_none=True)
                        nn.functional.cross_entropy(model(xb),yb).backward()
                        opt.step()
                return model.eval()

            def predict(model, indices):
                chunks = np.array_split(indices, max(1,int(np.ceil(len(indices)/1024))))
                with torch.no_grad():
                    return np.concatenate([model(torch.from_numpy(X[c]).to(device)).cpu().numpy() for c in chunks])

            model_real = fit_model(X[ids], args.seed+rep)
            real_scores = predict(model_real, ix_test)
            shuffled_test_scores = predict(model_real, shuffled_test)
            del model_real
            model_shuftrain = fit_model(X[shuffled_train], args.seed+rep)
            shuffled_train_scores = predict(model_shuftrain, ix_test)
            del model_shuftrain

            metrics_real = evaluate(real_scores, ix_test, test_groups, candidates, word, vocab, counts)
            metrics_test_shuf = evaluate(shuffled_test_scores, ix_test, test_groups, candidates, word, vocab, counts)
            metrics_train_shuf = evaluate(shuffled_train_scores, ix_test, test_groups, candidates, word, vocab, counts)
            row = dict(repeat=rep+1, fraction=fraction, train_sentences=n,
                       train_instances=len(ids), vocab_size=len(vocab),
                       test_sentences=len(test_groups), test_queries=len(ix_test),
                       test_eeg_swap_rate=test_swap_rate, test_word_swap_rate=test_label_swap_rate,
                       train_word_swap_rate=train_word_swap_rate,
                       real_bits=metrics_real['bits_per_query'],real_top1=metrics_real['top1'],real_mrr=metrics_real['mrr'],
                       test_shuffled_bits=metrics_test_shuf['bits_per_query'],test_shuffled_top1=metrics_test_shuf['top1'],
                       train_shuffled_bits=metrics_train_shuf['bits_per_query'],train_shuffled_top1=metrics_train_shuf['top1'],
                       prior_bits=metrics_real['prior_bits_per_query'],prior_top1=metrics_real['prior_top1'],
                       chance_top1=metrics_real['chance_top1'],
                       delta_real_minus_test_shuf_bits=metrics_real['bits_per_query']-metrics_test_shuf['bits_per_query'],
                       delta_real_minus_train_shuf_bits=metrics_real['bits_per_query']-metrics_train_shuf['bits_per_query'],
                       delta_real_minus_prior_bits=metrics_real['bits_per_query']-metrics_real['prior_bits_per_query'])
            all_rows.append(row)
            print(f'  {int(fraction*100):3d}% | bits real={row["real_bits"]:+.4f}, test-shuf={row["test_shuffled_bits"]:+.4f}, train-shuf={row["train_shuffled_bits"]:+.4f}, prior={row["prior_bits"]:+.4f} | top1 real={row["real_top1"]:.4f}, test-shuf={row["test_shuffled_top1"]:.4f}, prior={row["prior_top1"]:.4f}',flush=True)
            with open(out/'results.csv','w',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=all_rows[0].keys());wr.writeheader();wr.writerows(all_rows)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.4))
    for col,label in [('real_bits','Real EEG'),('test_shuffled_bits','Test EEG shuffled'),
                      ('train_shuffled_bits','Train EEG shuffled'),('prior_bits','Frequency prior')]:
        vals=[np.mean([r[col] for r in all_rows if r['fraction']==f]) for f in FRACTIONS]
        ax.plot([10,25,50,100],vals,'-o',label=label)
    ax.axhline(0,linestyle='--',color='gray',linewidth=1)
    ax.set_xticks([10,25,50,100]);ax.set_xlabel('Training sentences (% of 320)')
    ax.set_ylabel('Uncalibrated retrieval log-score (bits/query)')
    ax.set_title('ZuCo SR learned word retrieval: controlled pilot')
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(out/'scaling_controlled.png',dpi=200)
    plt.close(fig)
    metadata=dict(analysis='Exploratory learned word-identity retrieval; NOT reference InfoNCE or EEG-to-Text BLEU',
                  repeats=args.repeats,epochs=args.epochs,seed=args.seed,
                  split='80 fixed held-out sentences; 320 training-pool; nested 32/80/160/320 within each repeat',
                  controls=['test EEG shuffled within subject+sentence, same EEG model',
                            'train EEG shuffled within subject+sentence, separately trained model',
                            'Laplace-smoothed unigram frequency prior from selected training sentences',
                            'uniform chance baseline'],
                  caveats=['Within each repeat, vocabulary is set by 32 training sentences, restricting test queries to covered classes.',
                           'Different repeats have different evaluated queries; paired comparisons must be within repeat.',
                           'The label-shuffling controls retain same subject+sentence, but cannot fully disentangle eye movements or word frequency.',
                           'Subject-specific scaler uses all 320 unlabeled training-pool sentences across fractions.',
                           'Raw model logits use fixed T=1; relative-uniform scores are uncalibrated, may be negative, and are NOT validated mutual-information bounds.',
                           'No tuning on test labels or test data.',
                           'No sentence generation or BLEU metrics.'])
    (out/'protocol.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('SAVED:',out/'results.csv',out/'scaling_controlled.png',out/'protocol.json',flush=True)

if __name__ == '__main__':
    main()
