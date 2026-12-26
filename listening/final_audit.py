"""Required auditory experiments only. P1/P2/E1/P3. See README for estimands."""
import argparse, os, json, gc, hashlib, csv, itertools
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import eigh
from scipy.stats import binomtest
from audio import load, lagged, Ridge, candidates, make_refs, score, emb, epoch, dump, ci, z, group_test, PAIRS, SEED, r2, donor
from trf_injection import varmean, decision

DEV=torch.device('cuda:0')
RHO=[0,.001,.003,.01,.03,.1]
GRID=np.logspace(-1,6,8)

def rng(*v): return np.random.default_rng(np.random.SeedSequence([SEED,*v]))
def read(p): return json.loads(Path(p).read_text())
def submean(d): return {r:float(np.mean(list(v.values()))) for r,v in d.items()}
def summary(x): return {'mean':float(np.mean(x)), 'ci95_conditional':ci(x),'n':len(x)}
def groups(subs,d): return {'all':make_refs(subs,len(subs)-1,SEED),'same4':make_refs(list(PAIRS if d=='fwd' else PAIRS.values()),3,SEED),'matched9':make_refs(subs,9,SEED)}
def subtract(Y,P): return {s:{r:Y[s][r]-P[s][r] for r in Y[s]} for s in Y}
def segment_map(Y,g):
    # Draw complete, contiguous 3 s windows from another run; no wrap or crossing run boundaries.
    R=sorted(Y); out={}
    for r in R:
        n=len(Y[r])//300; ds=g.choice([t for t in R if t!=r],n); starts=[int(g.integers(0,len(Y[int(t)])-299)) for t in ds]; out[r]=[(int(t),a) for t,a in zip(ds,starts)]
    return out

def apply_map(Y,M): return {r:np.concatenate([Y[t][a:a+300] for t,a in pairs],axis=0) for r,pairs in M.items()}
def crop(Y): return {s:{r:v[:len(v)//300*300] for r,v in yy.items()} for s,yy in Y.items()}
def p1(a):
    out=Path(a.out); ss,Y,F,cov,_=load(a.direction); C=candidates(cov); G=groups(ss,a.direction); raw=emb(Y); tau={k:score(raw,v,C)['tau_indices'] for k,v in G.items()}
    for typ in ['basic','extended']:
        dest=out/typ; end=dest/'summary.json'
        if end.exists(): continue
        X={r:lagged(f[:,:2] if typ=='basic' else f) for r,f in F.items()}; reg=Ridge(X,DEV); P={}; alphas={}
        for s in ss: P[s],alphas[s],_=reg.fit(Y[s])
        R=subtract(Y,P); Pcut=crop(P); fixed={k:{name:score(D,v,C,tau[k]) for name,D in [('raw',raw),('residual',emb(R)),('prediction_only',emb(P))]} for k,v in G.items()}
        dump(dest/'design.json',{'subjects':ss,'references':G,'alphas':alphas,'taus':tau,'repeats':20,'donor':'other run contiguous 300 sample windows','score':'fixed opposite parity raw calibrated temperature, conditional score not MI'})
        for rep in range(20):
            path=dest/f'repeat_{rep:02d}.json'
            if path.exists(): continue
            gen=rng(11,rep); maps={s:segment_map(Y[s],gen) for s in ss}; D={s:apply_map(Y[s],maps[s]) for s in ss}; post={s:apply_map(R[s],maps[s]) for s in ss}; N={s:{r:(z(gen.normal(size=D[s][r].shape))*D[s][r].std(0)+D[s][r].mean(0)).astype('f') for r in D[s]} for s in ss}; results={k:{} for k in G}
            for name,M in [('shuffled_raw',D),('pre_shuffle_then_subtract',subtract(D,Pcut)),('post_subtraction_shuffle',post),('noise_only',N),('noise_minus_prediction',subtract(N,Pcut))]:
                E=emb(M)
                for k,v in G.items(): results[k][name]=score(E,v,C,tau[k])
            dump(path,{'rep':rep,'maps':maps,'groups':results}); print('P1',a.direction,typ,rep,flush=True)
        rows=[read(dest/f'repeat_{i:02d}.json')['groups'] for i in range(20)]; result={}
        for k in G:
            subjects=sorted(G[k]); controls={}
            for name in rows[0][k]:
                for metric in ['subject_bits','subject_top1']:
                    vals={s:float(np.mean([row[k][name][metric][s] for row in rows])) for s in subjects}; controls[f'{name}_{metric}']={'subject':vals,**summary(list(vals.values()))}
            actual=fixed[k]['residual']['subject_bits']; floor=controls['pre_shuffle_then_subtract_subject_bits']['subject']; corr={s:actual[s]-floor[s] for s in subjects}; post=controls['post_subtraction_shuffle_subject_bits']['subject']; diff={s:floor[s]-post[s] for s in subjects}; result[k]={'fixed':fixed[k],'controls':controls,'corrected':{'subject':corr,**summary(list(corr.values()))},'corrected_top1':summary([fixed[k]['residual']['subject_top1'][s]-controls['pre_shuffle_then_subtract_subject_top1']['subject'][s] for s in subjects]),'pre_minus_post':{'subject':diff,**summary(list(diff.values()))}}
        dump(end,result); del X,reg,P,R; gc.collect(); torch.cuda.empty_cache()

class CV:
    """Run-level sufficient stats. Independently select ridge penalty by 3-fold inner CV.
    Center on training runs only. Outer holdout is always excluded from inner splits.
    """
    def __init__(self,X):
        self.X={r:torch.as_tensor(x,dtype=torch.float64,device=DEV) for r,x in X.items()}; self.runs=sorted(X); self.n={r:len(x) for r,x in self.X.items()}; self.sx={r:x.sum(0) for r,x in self.X.items()}; self.g={r:x.T@x for r,x in self.X.items()}; self.cache={}
    def stat(self,Y):
        st={}
        for r in self.runs:
            t=torch.as_tensor(Y[r],dtype=torch.float64,device=DEV); st[r]=(t.sum(0),self.X[r].T@t,(t*t).sum())
        return st
    def sums(self,rr,st): return sum(self.n[r] for r in rr),sum(self.sx[r] for r in rr),sum(self.g[r] for r in rr),sum(st[r][0] for r in rr),sum(st[r][1] for r in rr),sum(st[r][2] for r in rr)
    def coeff(self,rr,st,alpha):
        n,sx,g,sy,h,_=self.sums(rr,st); mx=sx/n; my=sy/n; G=g-torch.outer(sx,sx)/n; H=h-torch.outer(sx,sy)/n; G=(G+G.T)*.5; G.diagonal().add_(float(alpha)); w=torch.linalg.solve(G,H); return w,my-mx@w
    def sse(self,rr,st,w,b):
        n,sx,g,sy,h,yy=self.sums(rr,st); return float((yy-2*(w*h).sum()-2*(b*sy).sum()+(w*(g@w)).sum()+2*((sx@w)*b).sum()+n*(b*b).sum()).item())
    def choose(self,rr,st):
        # Deterministic folds by run index, independent of response. Grid fixed before results.
        folds=[rr[i::3] for i in range(3)]; err=np.zeros(len(GRID))
        for val in folds:
            tr=[r for r in rr if r not in val]; n,sx,g,sy,h,_=self.sums(tr,st); mx=sx/n; my=sy/n; G=g-torch.outer(sx,sx)/n; H=h-torch.outer(sx,sy)/n
            l,V=eigh(((G+G.T)*.5).cpu().numpy(),check_finite=False); l=torch.as_tensor(np.maximum(l,0),device=DEV); V=torch.as_tensor(V,device=DEV); U=V.T@H
            for j,alpha in enumerate(GRID):
                w=V@(U/(l+alpha)[:,None]); err[j]+=self.sse(val,st,w,my-mx@w)
        return float(GRID[np.argmin(err)])
    def predict(self,r,w,b): return (self.X[r]@w+b).float().cpu().numpy()
    def fit(self,Y,alpha=None,amount='all'):
        st=self.stat(Y); pred={}; alphas={}; co={}
        for r in self.runs:
            tr=[t for t in self.runs if t!=r]; tr=tr if amount=='all' else tr[::4]; a=self.choose(tr,st) if alpha is None else float(alpha); w,b=self.coeff(tr,st,a); pred[r]=self.predict(r,w,b); alphas[r]=a; co[r]=(w,b)
        return pred,alphas,co

def metrics(Y,p0,p1):
    R=sorted(Y); v0=r2([Y[r] for r in R],[p0[r] for r in R]); v1=r2([Y[r] for r in R],[p1[r] for r in R]); den=sum(np.square(Y[r]-Y[r].mean(0),dtype='d').sum(0) for r in R); delta=(sum(np.square(Y[r]-p0[r],dtype='d').sum(0)-np.square(Y[r]-p1[r],dtype='d').sum(0) for r in R))/np.maximum(den,1e-20)
    return {'r2_m0':v0,'r2_m1':v1,'delta_r2':v1-v0,'channel_mean_delta':float(delta.mean()),'channel_max_delta_exploratory':float(delta.max()),'channel_delta':delta.tolist(),'heldout_gaussian_loglik_gain_profile_descriptive':float(sum(Y[r].size for r in R)*.5*np.log(max(1-v0,1e-20)/max(1-v1,1e-20)))}

def p2(a):
    out=Path(a.out); ss,Y,F,_,lens=load(a.direction); A={r:lagged(f) for r,f in F.items()}; base=CV(A); total={r:sum(Y[s][r] for s in ss) for r in A}; lang=Path(a.lang)/a.direction
    # Canonical or explicitly labelled proxy arrays; see linguistic/provenance.json.
    ZB=None
    if all((lang/f'run-{r:02d}.npz').exists() for r in A):
        ZB={}
        for r in A:
            with np.load(lang/f'run-{r:02d}.npz') as d: v=d['Z'][:lens[r]]
            assert v.shape==(lens[r],2) and np.isfinite(v).all(); ZB[r]=lagged(v)
    else: print('BLOCKED Z-B: missing linguistic arrays; Z-A continues',flush=True)
    for s in ss:
        p=out/f'{s}.json'; prior=read(p) if p.exists() else {}; todo=['ZA']+(['ZB'] if ZB is not None else []); todo=[k for k in todo if k not in prior]
        if not todo: continue
        N={r:rng(21,int(s.split('-')[-1]),r).normal(size=Y[s][r].shape).astype('f') for r in A}; targets={'real':Y[s],'noise':N}; fits={k:base.fit(v) for k,v in targets.items()}; P,_,co=fits['real'];
        for kind in todo:
            Z={r:z((total[r]-Y[s][r])/(len(ss)-1)) for r in A} if kind=='ZA' else ZB; plus=CV({r:np.column_stack([A[r],Z[r]]) for r in A}); rows={}
            for label,V in targets.items():
                p0,aa,_=fits[label]; p1,bb,_=plus.fit(V); rows[label]={**metrics(V,p0,p1),'alpha_m0':aa,'alpha_m1':bb}
            # For each outer fold, P(S) is one mapping trained on the other runs only;
            # both models are refit to that fixed pseudo-target, excluding outer fold.
            q0={}; q1={}; null={}; aa={}; bb={}
            for r in A:
                w,b=co[r]; V={t:base.predict(t,w,b) for t in A}; st0=base.stat(V); st1=plus.stat(V); tr=[t for t in A if t!=r]; x=base.choose(tr,st0); y=plus.choose(tr,st1); u,i=base.coeff(tr,st0,x); v,j=plus.coeff(tr,st1,y); q0[r]=base.predict(r,u,i); q1[r]=plus.predict(r,v,j); null[r]=V[r]; aa[r]=x; bb[r]=y
            rows['prediction_only']={**metrics(null,q0,q1),'alpha_m0':aa,'alpha_m1':bb}; prior[kind]=rows; dump(p,prior); del plus; gc.collect(); torch.cuda.empty_cache(); print('P2',a.direction,s,kind,flush=True)
    result={}
    for kind in ['ZA','ZB']:
        rows={s:read(out/f'{s}.json')[kind] for s in ss if (out/f'{s}.json').exists() and kind in read(out/f'{s}.json')}
        if len(rows)!=len(ss): result[kind]={'status':'BLOCKED_OR_INCOMPLETE','completed':len(rows)}; continue
        result[kind]={label:{'subject':{s:v[label]['channel_mean_delta'] for s,v in rows.items()},**summary([v[label]['channel_mean_delta'] for v in rows.values()])} for label in ['real','noise','prediction_only']}
    dump(out/'summary.json',result)

def e1(a):
    root=Path(a.out); result={}; tests=[]
    for typ in ['basic','extended']:
        f=read(root/'P1/fwd'/typ/'summary.json'); r=read(root/'P1/rev'/typ/'summary.json')
        for g in ['all','matched9','same4']:
            for metric in ['raw','residual','corrected']:
                def get(d): return d[g]['corrected']['subject'] if metric=='corrected' else d[g]['fixed'][metric]['subject_bits']
                x,y=get(f),get(r); key=f'{typ}/{g}/{metric}'
                if g=='same4':
                    d=np.array([x[s]-y[t] for s,t in PAIRS.items()]); result[key]={'mean_difference':float(d.mean()),'paired_differences':d.tolist(),'exact_p_two_sided':float(np.mean([abs(np.mean(d*np.array(v)))>=abs(d.mean())-1e-15 for v in itertools.product([-1,1],repeat=4)]))}
                else: result[key]=group_test(x,y); tests.append(key)
    for k in ['ZA','ZB']:
        f=read(root/'P2/fwd/summary.json').get(k,{}); r=read(root/'P2/rev/summary.json').get(k,{})
        if 'real' in f and 'real' in r: key=f'P2/{k}'; result[key]=group_test(f['real']['subject'],r['real']['subject']); tests.append(key)
    order=sorted(tests,key=lambda k:result[k]['conditional_permutation_p_two_sided']); prev=0
    for i,k in enumerate(order): prev=max(prev,min(1,(len(order)-i)*result[k]['conditional_permutation_p_two_sided'])); result[k]['holm_p_conditional']=prev
    dump(root/'E1/summary.json',result)

# P3: same simulated inputs for all three methods. Non-oracle raw other-subject template.
def p3(a):
    out=Path(a.out); root=Path(a.root); ss,Y,F,cov,_=load('fwd'); C=candidates(cov); cal=ss[:3]; test=ss[3:]; refs=make_refs(test,len(test)-1,SEED); A={r:lagged(f) for r,f in F.items()}; base=CV(A)
    # Fixed response estimated from independent calibration subjects.
    V={r:np.mean([Y[s][r] for s in cal],axis=0) for r in A}; st=base.stat(V); rr=sorted(A); w,b=base.coeff(rr,st,1e3); P={r:base.predict(r,w,b) for r in A}; del st
    # Prespecified fixed regularization derived from P2 real training-only CV choices.
    # This is conditional on the observed calibration, not an independent new dataset.
    q=[read(root/'P2/fwd'/f'{s}.json')['ZA']['real'] for s in cal]; alpha0=float(np.median([x for v in q for x in v['alpha_m0'].values()])); alpha1=float(np.median([x for v in q for x in v['alpha_m1'].values()])); idx=rng(31).integers(0,len(test),(5000,len(test)))
    # Orthogonal projection operator cached per run (rank-revealing eigenbasis).
    project={}
    for r,X in base.X.items():
        xc=X-X.mean(0); G=xc.T@xc; l,U=eigh(G.cpu().numpy(),check_finite=False); keep=l>max(l.max()*1e-10,1e-10); project[r]=(torch.as_tensor(U[:,keep],device=DEV),torch.as_tensor(l[keep],device=DEV)); del xc,G
    dump(out/'design.json',{'rho':RHO,'strengths':[1,2],'training_amount':['few','all'],'calibration':cal,'test':test,'alpha0':alpha0,'alpha1':alpha1,'few':'every fourth sorted training run, 5 of 19','alpha_rule':'fixed medians of calibration participants P2 outer-fold inner-CV choices, not separately tuned per simulated condition','decision':'one-sided bootstrap 5th percentile >0; report conditional CIs','floor_repeats':20,'signal':'fresh 4-dimensional segment random design per replicate projected orthogonal to lagged A, shared spatial mixing; non-oracle template','limitations':['fixed original dataset and calibration mapping','offline within-run z scoring inherited from original load','FPR and power conditional on overlapping references','donor full-run cyclic wrap can introduce joins','P3 fixed alpha differs from P2 adaptive CV; this validates fixed-alpha variant']})
    for rep in range(a.start,a.stop):
        path=out/f'repeat_{rep:02d}.json'
        if path.exists(): continue
        gen=rng(32,rep); J={}; Q=gen.normal(size=(4,128)); projection={}
        for r,X in base.X.items():
            n=len(X); Z=torch.as_tensor(np.repeat(gen.normal(size=((n+299)//300,4)),300,axis=0)[:n],device=DEV); Z-=Z.mean(0); xc=X-X.mean(0); U,l=project[r]; Z-=xc@(U@((U.T@(xc.T@Z))/l[:,None])); Z/=Z.std(0,unbiased=False).clamp_min(1e-10); rel=float((xc.T@Z).norm()/(xc.norm()*Z.norm())); assert rel<1e-5,(r,rel); projection[r]=rel; J[r]=(Z@torch.as_tensor(Q,device=DEV)).float().cpu().numpy(); del xc,Z
        jvar=varmean(J); D={}; maps={}
        for s in test: D[s],maps[s]=donor(Y[s],gen)
        # Fixed donor segment maps for floor, paired across strengths, rho and methods.
        floor_maps=[{s:segment_map(D[s],rng(33,rep,k,i)) for i,s in enumerate(test)} for k in range(20)]
        rows=[]
        for c in [1,2]:
            bg={s:{r:D[s][r]+c*P[r] for r in rr} for s in test}; v={s:varmean(bg[s]) for s in test}
            for rho in RHO:
                Ysim={s:{r:(bg[s][r]+np.sqrt(rho/(1-rho)*v[s]/jvar)*J[r]).astype('f') for r in rr} for s in test}; total={r:sum(Ysim[s][r] for s in test) for r in rr}; taus=score(emb(Ysim),refs,C)['tau_indices']
                # Hold each subject's actual simulated EEG fixed, use the same raw template for M1 as P2.
                preds={a:{} for a in ['few','all']}; deltas={a:{} for a in preds}
                for s in test:
                    Z={r:z((total[r]-Ysim[s][r])/(len(test)-1)) for r in rr}; plus=CV({r:np.column_stack([A[r],Z[r]]) for r in rr})
                    for amount in preds:
                        p0,_,_=base.fit(Ysim[s],alpha0,amount); p1,_,_=plus.fit(Ysim[s],alpha1,amount); preds[amount][s]=p0; deltas[amount][s]=metrics(Ysim[s],p0,p1)['channel_mean_delta']
                    del plus; gc.collect(); torch.cuda.empty_cache()
                for amount,P0 in preds.items():
                    actual=score(emb(subtract(Ysim,P0)),refs,C,taus)['subject_bits']; Pcut=crop(P0); floors=[]
                    for mm in floor_maps:
                        sh={s:apply_map(Ysim[s],mm[s]) for s in test}; floors.append(score(emb(subtract(sh,Pcut)),refs,C,taus)['subject_bits'])
                    floor={s:float(np.mean([v[s] for v in floors])) for s in test}; corr={s:actual[s]-floor[s] for s in test}
                    for method,vals in [('subtraction_retrieval',actual),('floor_corrected',corr),('nested_TRF_raw_template',deltas[amount])]: rows.append({'repeat':rep,'strength':c,'rho':rho,'amount':amount,'method':method,'subject_scores':vals,**decision([vals[s] for s in test],idx)})
                print('P3',rep,c,rho,flush=True); del Ysim,preds,deltas,total; gc.collect()
            del bg
        dump(path,{'repeat':rep,'rows':rows,'donor_maps':maps,'projection':projection,'spatial_weights':Q.tolist()}); del D,J

def aggregate(a):
    out=Path(a.out); rows=[]; seen=set()
    for p in out.glob('shard_*/repeat_*.json'):
        d=read(p); assert d['repeat'] not in seen; seen.add(d['repeat']); assert len(d['rows'])==72; rows+=d['rows']
    assert seen==set(range(50)),f'missing repeats: {set(range(50))-seen}'
    results=[]
    for c,amount,rho,method in itertools.product([1,2],['few','all'],RHO,['subtraction_retrieval','floor_corrected','nested_TRF_raw_template']):
        q=[v for v in rows if (v['strength'],v['amount'],v['rho'],v['method'])==(c,amount,rho,method)]; assert len(q)==50; k=sum(v['detected'] for v in q); I=binomtest(k,50).proportion_ci(method='wilson'); results.append({'strength':c,'amount':amount,'rho':rho,'method':method,'detections':k,'n':50,'rate':k/50,'ci_low':float(I.low),'ci_high':float(I.high)})
    dump(out/'summary.json',results)
    with (out/'rates.csv').open('w') as f: w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for c,amount in itertools.product([1,2],['few','all']):
        fig,ax=plt.subplots(figsize=(6,4))
        for m in ['subtraction_retrieval','floor_corrected','nested_TRF_raw_template']:
            q=[x for x in results if x['strength']==c and x['amount']==amount and x['method']==m]; v=np.array([x['rate'] for x in q]); ax.errorbar(range(len(q)),v,yerr=np.maximum(0,[v-np.array([x['ci_low'] for x in q]),np.array([x['ci_high'] for x in q])-v]),marker='o',capsize=3,label=m)
        ax.set(xticks=range(len(RHO)),xticklabels=[f'{100*x:g}%' for x in RHO],xlabel='Nominal injected variance fraction',ylabel='Detection rate',ylim=(0,1.05)); ax.axhline(.05,ls='--',color='gray'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/f'power_{c}_{amount}.png',dpi=200); plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['p1','p2','e1','p3','aggregate']); p.add_argument('--direction',choices=['fwd','rev'],default='fwd'); p.add_argument('--out',required=True); p.add_argument('--root',default='.'); p.add_argument('--lang',default='linguistic'); p.add_argument('--start',type=int,default=0); p.add_argument('--stop',type=int,default=50); a=p.parse_args(); globals()[a.stage](a)
