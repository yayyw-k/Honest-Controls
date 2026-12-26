#!/usr/bin/env python3
"""E1/E2/E3/E9. Original 100 Hz, 0–500 ms lag, 38 features, 12 acoustic-matched candidates.
E3 uses across-run donors (new analysis), E2 uses leave-one-subject-out raw EEG templates.
E9 is a conditional simulation with fixed synthetic design and independent calibration subjects.
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1])); import paths as _paths
import argparse, json, sys, os, gc, csv, itertools
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.linalg import eigh
import torch

ROOT=_paths.WORK/'reading'
PAIRS={'sub-05':'sub-04','sub-06':'sub-06','sub-07':'sub-08','sub-10':'sub-10'}
SEED=20261209
TAUS=np.logspace(-2.5,.5,13)

def dump(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(x,indent=2,allow_nan=False)); tmp.replace(p)
def ci(x,seed=SEED):
    x=np.asarray(x,float); rng=np.random.default_rng(seed); return np.quantile(x[rng.integers(0,len(x),(5000,len(x)))].mean(1),[.025,.975]).tolist()
def z(x):
    x=np.asarray(x,dtype=np.float32); return (x-x.mean(0))/(x.std(0)+1e-8)
def normalize(x):
    x=x-x.mean(-1,keepdims=True); return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def epoch(y):
    n=len(y)//300; return normalize(y[:300*n].reshape(n,150,2,-1).mean(2).transpose(0,2,1).reshape(n,-1))
def lagged(S):
    S=z(S); n,d=S.shape; X=np.zeros((n,51*d),np.float32)
    for k in range(51): X[k:,k*d:(k+1)*d]=S[:n-k]
    return X

def load(direction):
    folder=ROOT/f'bro_feat_{direction}'; subs=sorted({p.name.split('_')[0] for p in folder.glob('sub-*_run-*.npz')}); assert len(subs)==(19 if direction=='fwd' else 10),subs
    raw={s:{} for s in subs}; feats={}; cov={}; lens={}
    for r in range(1,21):
        with np.load(folder/f'stim_run-{r:02d}.npz') as d: env=d['env']; onset=d['onset']
        with np.load(ROOT/'bro_feat_mel'/f'{direction}_run-{r:02d}.npz') as d:
            A=d['X']; names=list(d['names']); assert A.shape==(len(env),37) and int(d['fs'])==100; assert names[:16]==[f'mel_{i+1}' for i in range(16)] and names[16:20]==['spectral_edge','acoustic_onset','phoneme_onset','word_onset']
        S=np.column_stack([env,onset,A[:,:17],A[:,18:]]); assert S.shape[1]==38 and np.isfinite(S).all()
        for s in subs:
            with np.load(folder/f'{s}_run-{r:02d}.npz') as d:
                assert float(d['align_ratio'])>=3; y=d['eeg'].T[:len(S)]; assert y.shape[1]==128 and np.isfinite(y).all(); raw[s][r]=y.astype(np.float32)
        n=min([len(S)]+[len(raw[s][r]) for s in subs]); lens[r]=n
        feats[r]=S[:n]; a=S[:n//300*300,:19].reshape(-1,300,19); cov[r]=np.column_stack([a.mean(1),a.std(1)])
        for s in subs: raw[s][r]=z(raw[s][r][:n])
    return subs,raw,feats,cov,lens

class Ridge:
    """Centered sufficient statistics and GCV, training runs only, same grid as original.
    Feature construction is run-local; no EEG target from held-out run used in fit.
    """
    def __init__(self,X,device):
        self.device=device; self.X={r:torch.as_tensor(v,dtype=torch.float64,device=device) for r,v in X.items()}; self.runs=sorted(X)
        self.n={r:len(x) for r,x in self.X.items()}; self.sx={r:x.sum(0).cpu().numpy() for r,x in self.X.items()}; self.g={r:(x.T@x).cpu().numpy() for r,x in self.X.items()}
        self.nt=sum(self.n.values()); self.sxt=sum(self.sx.values()); self.gt=sum(self.g.values()); self.eigs={}
        for r in self.runs:
            n=self.nt-self.n[r]; sx=self.sxt-self.sx[r]; g=self.gt-self.g[r]-np.outer(sx,sx)/n; l,V=eigh((g+g.T)/2,check_finite=False); self.eigs[r]=(np.maximum(l,0),V)
    def stats(self,Y):
        result={}
        for r,y in Y.items():
            yy=np.asarray(y,np.float64); assert len(yy)==self.n[r]; result[r]=(yy.sum(0),(self.X[r].T@torch.as_tensor(yy,device=self.device)).cpu().numpy(),float(np.square(yy).sum()))
        return result
    def coef(self,st,r,alpha=None):
        tr=[k for k in self.runs if k!=r]; n=self.nt-self.n[r]; mx=(self.sxt-self.sx[r])/n; my=sum(st[k][0] for k in tr)/n; xy=sum(st[k][1] for k in tr)-n*np.outer(mx,my); yy=sum(st[k][2] for k in tr)-n*(my@my); l,V=self.eigs[r]; U=V.T@xy
        if alpha is None:
            q=(U*U).sum(1)/np.maximum(l,1e-12); q[l<max(1e-10,l.max()*1e-12)]=0
            def gcv(a):
                d=l/(l+a); return n*max(0,yy-np.sum((2*d-d*d)*q))/(n-d.sum())**2
            alpha=float(min(np.logspace(-1,6,15),key=gcv))
        w=V@(U/(l+alpha)[:,None]); return w,my-mx@w,float(alpha)
    def predict(self,r,w,b): return (self.X[r]@torch.as_tensor(w,device=self.device)+torch.as_tensor(b,device=self.device)).float().cpu().numpy()
    def fit(self,Y,alphas=None):
        st=self.stats(Y); out={}; aa={}; co={}
        for r in self.runs:
            w,b,a=self.coef(st,r,None if alphas is None else alphas[r]); out[r]=self.predict(r,w,b); aa[r]=a; co[r]=(w,b)
        return out,aa,co

def r2(Y,P):
    ss=sum(float(np.square(y-p,dtype=np.float64).sum()) for y,p in zip(Y,P)); den=sum(float(np.square(y-y.mean(0),dtype=np.float64).sum()) for y in Y); return 1-ss/max(den,1e-20)

def donor(runs,rng):
    """One-to-one cross-run derangement, different target and donor run; crop or tile donor if shorter."""
    rr=np.array(sorted(runs)); order=rng.permutation(rr); shift=int(rng.integers(1,len(order))); mapping=dict(zip(order,np.roll(order,shift))); out={}; meta={}
    for r in rr:
        d=int(mapping[r]); assert d!=r; y=runs[d]; n=len(runs[r]); start=int(rng.integers(len(y))); idx=(start+np.arange(n))%len(y); out[int(r)]=y[idx]; meta[str(r)]={'donor_run':d,'offset':start,'wraps':int((start+n-1)//len(y))}
    return out,meta

def candidates(cov):
    from scipy.spatial.distance import cdist
    out={}
    for r,a in cov.items():
        a=z(a); d=cdist(a,a,'sqeuclidean'); np.fill_diagonal(d,-1); C=np.argsort(d,axis=1,kind='stable')[:,:12]; assert C.shape[1]==12 and np.all(C[:,0]==np.arange(len(C))); out[r]=C
    return out

def make_refs(subs,k,seed):
    rng=np.random.default_rng(seed); return {s:sorted(rng.choice([t for t in subs if t!=s],k,replace=False).tolist()) for s in subs}

def score(D,refs,C,taus=None):
    """Cross-subject retrieval. Query subject excluded. Tau calibrated opposite run parity.
    Optional common tau fixes temperature across paired conditions. Outputs per-subject rows.
    """
    subs=sorted(refs); A=np.zeros((len(subs),2,len(TAUS))); N=np.zeros((len(subs),2)); top=np.zeros(len(subs)); t10=np.zeros(len(subs))
    for i,s in enumerate(subs):
        for r,ids in C.items():
            Q=D[s][r]; T=normalize(np.mean([D[t][r] for t in refs[s]],axis=0)); assert len(Q)==len(ids)==len(T)
            sim=(Q@T.T).astype(np.float64); v=np.take_along_axis(sim,ids,axis=1); right=v[:,0]; fold=r%2
            for j in (range(len(TAUS)) if taus is None else [taus[fold]]):
                tau=TAUS[j]; A[i,fold,j]=(np.log2(v.shape[1])+(right/tau-logsumexp(v/tau,axis=1))/np.log(2)).sum()
            N[i,fold]+=len(v); gt=(v>right[:,None]).sum(1); eq=(v==right[:,None]).sum(1); top[i]+=np.sum((gt==0)/eq); t10[i]+=np.clip((10-gt)/eq,0,1).sum()
    if taus is None: taus=[int(np.argmax(A[:,1-f].sum(0)/N[:,1-f].sum())) for f in range(2)]
    b=(A[:,0,taus[0]]+A[:,1,taus[1]])/N.sum(1)
    return {'bits':float(b.mean()),'ci95_conditional':ci(b),'subject_bits':dict(zip(subs,b.tolist())),'subject_top1':dict(zip(subs,(top/N.sum(1)).tolist())),'subject_top10':dict(zip(subs,(t10/N.sum(1)).tolist())),'top1':float((top/N.sum(1)).mean()),'top10':float((t10/N.sum(1)).mean()),'queries':int(N.sum()),'tau_indices':list(taus),'candidate_count':12}

def emb(data): return {s:{r:epoch(v) for r,v in rr.items()} for s,rr in data.items()}

def e23(args):
    out=Path(args.out); d=args.direction; subs,raw,feat,cov,lens=load(d); C=candidates(cov); device=torch.device('cuda:0'); groups={'all':make_refs(subs,len(subs)-1,SEED),'same4':make_refs(list(PAIRS if d=='fwd' else PAIRS.values()),3,SEED),'matched9':make_refs(subs,9,SEED)}
    dump(out/'design.json',{'direction':d,'common_lengths':lens,'references':groups,'seed':SEED,'limitations':['common-length crop and within-run z-scoring: matches original offline protocol, not causal normalization','fixed template bootstrap conditional on overlapping templates','matched9 uses all queries, nine fixed references per query','candidate matching based on acoustic features only']})
    # E3: use both acoustic feature sets; same cross-run donor schedule across conditions.
    X0={r:lagged(a[:,:2]) for r,a in feat.items()}; X1={r:lagged(a) for r,a in feat.items()}
    preds={}; alphas={}; realraw=emb(raw); base_tau={g:score(realraw,refs,C)['tau_indices'] for g,refs in groups.items()}
    for name,X in [('basic',X0),('extended',X1)]:
        reg=Ridge(X,device); pred={}; aa={}; coefs={}
        for s in subs:
            pred[s],aa[s],coefs[s]=reg.fit(raw[s]); print('E3 TRF',d,name,s,flush=True)
        preds[name]=pred; alphas[name]=aa
        if name=='extended': reg0=reg; coef0=coefs
        else: del reg; torch.cuda.empty_cache()
        fixed={g:{} for g in groups}
        residual=emb({s:{r:raw[s][r]-pred[s][r] for r in raw[s]} for s in subs}); pp=emb(pred)
        for g,refs in groups.items():
            for k,M in [('actual_residual',residual),('prediction_only',pp),('raw',realraw)]: fixed[g][k]=score(M,refs,C,base_tau[g])
        del residual,pp
        repeats=[]
        for rep in range(20):
            existing=out/f"E3_{name}_repeat_{rep:02d}.json"
            if existing.exists():
                prior=json.loads(existing.read_text()); assert prior["repeat"]==rep and set(prior["groups"])==set(groups); repeats.append(prior); print("E3 reused repeat",d,name,rep,flush=True); continue
            rng=np.random.default_rng(SEED+rep); D={}; meta={}; noise={}
            for s in subs:
                D[s],meta[s]=donor(raw[s],rng); noise[s]={r:rng.normal(0,1,raw[s][r].shape).astype(np.float32) for r in raw[s]}
            row={'repeat':rep,'donors':meta,'groups':{g:{} for g in groups}}
            for k,M in [('shuffled',emb(D)),('shuffled_minus_prediction',emb({s:{r:D[s][r]-pred[s][r] for r in D[s]} for s in subs})),('noise_minus_prediction',emb({s:{r:noise[s][r]-pred[s][r] for r in noise[s]} for s in subs})),('noise_only',emb(noise))]:
                for g,refs in groups.items(): row['groups'][g][k]=score(M,refs,C,base_tau[g])
            repeats.append(row); dump(out/f'E3_{name}_repeat_{rep:02d}.json',row); print('E3',d,name,rep,flush=True); del D,noise,M,row; gc.collect()
        summary={}
        for g in groups:
            ss=sorted(groups[g]); actual=fixed[g]['actual_residual']['subject_bits']; floor={s:float(np.mean([v['groups'][g]['shuffled_minus_prediction']['subject_bits'][s] for v in repeats])) for s in ss}; null={s:float(np.mean([v['groups'][g]['shuffled']['subject_bits'][s] for v in repeats])) for s in ss}; delta={s:actual[s]-floor[s] for s in ss}; gain={s:floor[s]-null[s] for s in ss}
            summary[g]={'fixed':fixed[g],'floor_subject_bits':floor,'floor_bits':float(np.mean(list(floor.values()))),'floor_ci95_conditional':ci(list(floor.values())),'corrected_score_difference':float(np.mean(list(delta.values()))),'corrected_subject_bits':delta,'corrected_ci95_conditional':ci(list(delta.values())),'leakage_gain_over_shuffled':float(np.mean(list(gain.values()))),'leakage_gain_ci95_conditional':ci(list(gain.values()))}
        dump(out/f'E3_{name}.json',{'summary':summary,'alpha':aa,'temperature':'opposite-parity raw calibration shared across conditions; not identical to legacy condition-specific temperatures','score_difference_not_MI':True})
    # E2: raw other-subject template, no subtraction. Use instantaneous aligned 128 EEG predictors.
    # P(S) null generated per outer fold from that fold's actual M0 coefficients; the training pseudo-target never sees heldout EEG.
    total={r:sum(raw[s][r] for s in subs) for r in feat}; partial=out/'E2_subjects.json'; rows=json.loads(partial.read_text()) if partial.exists() else []
    for s in subs:
        if len([v for v in rows if v['subject']==s])==3 and (out/f'E2_alpha_{s}.json').exists():
            print('E2 reused subject',d,s,flush=True); continue
        rows=[v for v in rows if v['subject']!=s]
        Z={r:z((total[r]-raw[s][r])/(len(subs)-1)) for r in feat}; Xplus={r:np.column_stack([X1[r],Z[r]]) for r in feat}; reg1=Ridge(Xplus,device)
        p0=preds['extended'][s]; p1,a1,_=reg1.fit(raw[s]); noise_rng=np.random.default_rng(SEED+int(s.split('-')[-1])); N={r:noise_rng.normal(0,1,raw[s][r].shape).astype(np.float32) for r in feat}; n0,na0,_=reg0.fit(N); n1,na1,_=reg1.fit(N)
        # For prediction-only fold, sufficient statistics from a fixed acoustic linear mapping on train and heldout design.
        # Compute D1^T D0 once per run. No target EEG is used in constructing heldout pseudo-target.
        cross={r:(reg1.X[r].T@reg0.X[r]).cpu().numpy() for r in feat}; pnull0={}; pnull1={}; ynull={}; nullalpha={}
        for r in feat:
            w,b=coef0[s][r]; st0={}; st1={}
            for k in feat:
                sy=reg0.sx[k]@w+reg0.n[k]*b; xy0=reg0.g[k]@w+np.outer(reg0.sx[k],b); xy1=cross[k]@w+np.outer(reg1.sx[k],b); yy=float(np.sum(w*(reg0.g[k]@w))+2*(reg0.sx[k]@w)@b+reg0.n[k]*(b@b)); st0[k]=(sy,xy0,yy); st1[k]=(sy,xy1,yy)
            w0,b0,a0=reg0.coef(st0,r); w1,b1,a=reg1.coef(st1,r); ynull[r]=reg0.predict(r,w,b); pnull0[r]=reg0.predict(r,w0,b0); pnull1[r]=reg1.predict(r,w1,b1); nullalpha[r]=[a0,a]
        for label,Y,P0,P1 in [('real',raw[s],p0,p1),('noise',N,n0,n1),('prediction_only',ynull,pnull0,pnull1)]:
            v0=r2([Y[r] for r in feat],[P0[r] for r in feat]); v1=r2([Y[r] for r in feat],[P1[r] for r in feat]); rows.append({'subject':s,'condition':label,'r2_m0':v0,'r2_m1':v1,'delta_r2':v1-v0,'runs':[{'run':r,'r2_m0':r2([Y[r]],[P0[r]]),'r2_m1':r2([Y[r]],[P1[r]])} for r in feat]})
        dump(out/'E2_subjects.json',rows); dump(out/f'E2_alpha_{s}.json',{'real_m0':alphas['extended'][s],'real_m1':a1,'noise_m0':na0,'noise_m1':na1,'prediction_only':nullalpha}); print('E2',d,s,flush=True); del reg1,Xplus,Z,cross; gc.collect(); torch.cuda.empty_cache()
    summary={}
    for label in ['real','noise','prediction_only']:
        x=[r['delta_r2'] for r in rows if r['condition']==label]; summary[label]={'mean_delta_r2':float(np.mean(x)),'ci95_conditional':ci(x),'n':len(x)}
    dump(out/'E2.json',{'summary':summary,'predictors':'M0 38 lagged acoustic features; M1 + instantaneous raw aligned other-subject EEG mean (target subject excluded)','limitations':['M1 is additional stimulus-locked predictability, not uniquely linguistic or semantic','common-length run cropping and offline within-run z-score','GCV training-only independently for M0 and M1','prediction-only target generated with each heldout fold training-only M0 coefficients','no claim of statistical independence from overlapping templates']})


def group_test(f,r):
    """Partially paired label permutation on fixed scores; not a full retraining randomization."""
    rng=np.random.default_rng(SEED); fs=[s for s in f if s not in PAIRS]; rs=[s for s in r if s not in PAIRS.values()]; un=np.array([f[s] for s in fs]+[r[s] for s in rs]); a=np.array([f[s] for s in PAIRS]); b=np.array([r[t] for t in PAIRS.values()]); x=np.array(list(f.values())); y=np.array(list(r.values())); obs=x.mean()-y.mean(); p=0
    for _ in range(10000):
        flip=rng.integers(0,2,len(a)).astype(bool); aa=np.where(flip,b,a); bb=np.where(flip,a,b); u=rng.permutation(un); v=(aa.sum()+u[:len(fs)].sum())/len(x)-(bb.sum()+u[len(fs):].sum())/len(y); p+=abs(v)>=abs(obs)-1e-15
    boot=[]
    for _ in range(5000):
        ix=rng.integers(0,len(a),len(a)); xx=np.r_[a[ix],rng.choice([f[s] for s in fs],len(fs))]; yy=np.r_[b[ix],rng.choice([r[s] for s in rs],len(rs))]; boot.append(xx.mean()-yy.mean())
    pooled=np.sqrt(((len(x)-1)*x.var(ddof=1)+(len(y)-1)*y.var(ddof=1))/(len(x)+len(y)-2)); return {'mean_difference':float(obs),'conditional_permutation_p_two_sided':float((p+1)/10001),'ci95_conditional':np.quantile(boot,[.025,.975]).tolist(),'cohen_d_descriptive':float(obs/pooled) if pooled>0 else None,'paired_subject_mapping':PAIRS,'limitations':'fixed scores and overlapping templates; exchangeability conditional on group composition, not definitive population-level randomization'}

def e1(args):
    out=Path(args.out); f=json.loads((out/'fwd/E3_extended.json').read_text())['summary']; r=json.loads((out/'rev/E3_extended.json').read_text())['summary']; result={}
    for g in ['all','matched9']:
        result[g]={}
        for key in ['raw_residual','floor_corrected']:
            def get(d): return d[g]['fixed']['actual_residual']['subject_bits'] if key=='raw_residual' else d[g]['corrected_subject_bits']
            result[g][key]=group_test(get(f),get(r))
    a=f['same4']['fixed']['actual_residual']['subject_bits']; b=r['same4']['fixed']['actual_residual']['subject_bits']; diff=np.array([a[s]-b[t] for s,t in PAIRS.items()]); result['same4']={'paired_differences':diff.tolist(),'exact_p_two_sided':float(np.mean([abs(np.mean(diff*np.array(v)))>=abs(diff.mean())-1e-15 for v in itertools.product([-1,1],repeat=4)])),'mean_difference':float(diff.mean())}
    # E2 forward/reverse difference under same partially-paired procedure
    f2=json.loads((out/'fwd/E2_subjects.json').read_text()); r2_=json.loads((out/'rev/E2_subjects.json').read_text()); result['E2_direction']=group_test({v['subject']:v['delta_r2'] for v in f2 if v['condition']=='real'},{v['subject']:v['delta_r2'] for v in r2_ if v['condition']=='real'})
    dump(out/'E1.json',result)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['e23','e1','e9','e9aggregate']); p.add_argument('--direction',choices=['fwd','rev'],default='fwd'); p.add_argument('--out',required=True); p.add_argument('--rep-start',type=int,default=0); p.add_argument('--rep-stop',type=int,default=50); a=p.parse_args()
    if a.stage=='e23': e23(a)
    elif a.stage=='e1': e1(a)
    elif a.stage=='e9':
        from trf_injection import e9
        e9(a)
    else:
        from trf_injection import aggregate
        aggregate(a.out)
