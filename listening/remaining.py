import argparse, csv, gc, json, itertools
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import eigh
from scipy.stats import binomtest
from audio import load, lagged, Ridge, candidates, make_refs, score, emb, dump, ci, z, SEED
from final_audit import CV, DEV, rng, read, summary, subtract, segment_map, apply_map, crop, metrics
from trf_injection import varmean, decision

RHO=[0,.001,.003,.01,.03]
METHODS=['subtraction_retrieval','floor_corrected','nested_TRF_raw_template','nested_TRF_orthogonal_template']

def make_projector(base):
    # Same centered eigenspace and rank cutoff as P3 v1. Centering removes intercept too.
    p={}
    for r,X in base.X.items():
        xc=X-X.mean(0); G=xc.T@xc
        l,U=eigh(G.cpu().numpy(),check_finite=False)
        keep=l>max(l.max()*1e-10,1e-10)
        p[r]=(torch.as_tensor(U[:,keep],device=DEV),torch.as_tensor(l[keep],device=DEV))
        del xc,G
    return p

def project(base,pr,r,V):
    X=base.X[r]; xc=X-X.mean(0); U,l=pr[r]
    V=torch.as_tensor(V,dtype=torch.float64,device=DEV); V=V-V.mean(0)
    V=V-xc@(U@((U.T@(xc.T@V))/l[:,None]))
    den=xc.norm()*V.norm(); rel=float((xc.T@V).norm()/den) if float(den)>0 else 0.
    assert rel<1e-5,(r,rel)
    return V,rel

def nested(base,A,pr,Y,ss,alpha0,alpha1):
    total={r:sum(Y[s][r] for s in ss) for r in A}; vals={m:{} for m in METHODS[2:]}; ortho={}
    for s in ss:
        Z={r:z((total[r]-Y[s][r])/(len(ss)-1)) for r in A}
        P0,_,_=base.fit(Y[s],alpha0,'all')
        ortho[s]={}
        for m in METHODS[2:]:
            if m==METHODS[2]: W=Z
            else:
                W={}
                for r in A:
                    v,rel=project(base,pr,r,Z[r]); W[r]=v.float().cpu().numpy(); ortho[s][r]=rel
            plus=CV({r:np.column_stack([A[r],W[r]]) for r in A})
            P1,_,_=plus.fit(Y[s],alpha1,'all')
            vals[m][s]=metrics(Y[s],P0,P1)['channel_mean_delta']
            del plus,P1; gc.collect(); torch.cuda.empty_cache()
        del P0
    return vals,ortho

def fixed_retrieval(Y,ss,P,C,refs):
    taus=score(emb(Y),refs,C)['tau_indices']
    actual=score(emb(subtract(Y,P)),refs,C,taus)['subject_bits']
    return taus,actual

def floor_retrieval(Y,ss,P,C,refs,taus,floor_maps,actual):
    fs=[]
    for mm in floor_maps:
        sh={s:apply_map(Y[s],mm[s]) for s in ss}
        fs.append(score(emb(subtract(sh,P)),refs,C,taus)['subject_bits'])
    floor={s:float(np.mean([v[s] for v in fs])) for s in ss}
    return {s:actual[s]-floor[s] for s in ss}

def r1(a):
    out=Path(a.out); old=Path(a.old); direction=a.direction
    all_ss,raw,F,cov,_=load(direction); ss=all_ss[3:] if direction=='fwd' else all_ss
    C=candidates(cov); refs=make_refs(ss,len(ss)-1,SEED)
    A_full={r:lagged(f) for r,f in F.items()}
    # P1 pipeline: fit on original participant EEG using held-out-run GCV,
    # then retain prediction at the recipient/evaluation run (not donor run).
    reg=Ridge(A_full,DEV); P={}; alphas={}
    for s in ss: P[s],alphas[s],_=reg.fit(raw[s]); print('R1 fixed P',direction,s,flush=True)
    del reg; gc.collect(); torch.cuda.empty_cache()
    Y=crop({s:raw[s] for s in ss}); P=crop(P); del raw
    A={r:x[:len(Y[ss[0]][r])] for r,x in A_full.items()}; del A_full
    base=CV(A); pr=make_projector(base); rr=sorted(A)
    # Retain P3-v1 fixed regularization from the three independent forward calibration subjects.
    # For reverse, use the same fixed penalties and all ten subjects (no reverse subjects dropped).
    cal=all_ss[:3] if direction=='fwd' else read(old/'P3/shard_0/design.json')['calibration']
    q=[read(old/'P2/fwd'/f'{s}.json')['ZA']['real'] for s in cal]
    alpha0=float(np.median([x for v in q for x in v['alpha_m0'].values()]))
    alpha1=float(np.median([x for v in q for x in v['alpha_m1'].values()]))
    idx=rng(31).integers(0,len(ss),(5000,len(ss)))
    bgname='shuffled' if direction=='fwd' else 'reverse_real'
    dump(out/'design.json',{'background':bgname,'direction':direction,'subjects':ss,'references':refs,'calibration':cal,'rho':RHO if direction=='fwd' else [0],'strength':1,'amount':'all','seed':SEED,'repeats':50,'floor_repeats':20,'subtraction':'P1 original-EEG LORO GCV prediction at recipient S; subtract 1*P, no synthetic acoustic addition','p1_alpha_by_subject':alphas,'nested_alpha0':alpha0,'nested_alpha1':alpha1,'projection':'run-wise centered A, original P3 eigen cutoff, no rescaling of ZA_perp','decision':'P3 v1 fixed subject bootstrap 5th percentile > 0','donor':'P1 contiguous 300-sample windows from another run of same participant, no wrap; both conditions cropped to complete windows','reverse_note':'same fixed reverse EEG repeated; only randomized floor changes; descriptive detection fractions, not independent FPR trials'})
    rev_fixed=None
    for rep in range(a.start,a.stop):
        path=out/f'repeat_{rep:02d}.json'
        if path.exists():
            d=read(path); assert d['repeat']==rep and len(d['rows'])==(20 if direction=='fwd' else 4); continue
        gen=rng(32,rep); maps={}; Q=None; inj_proj={}
        if direction=='fwd':
            J={}; Q=gen.normal(size=(4,128))
            for r in rr:
                n=len(A[r]); V=np.repeat(gen.normal(size=((n+299)//300,4)),300,axis=0)[:n]
                Z,_=project(base,pr,r,V); Z/=Z.std(0,unbiased=False).clamp_min(1e-10)
                xc=base.X[r]-base.X[r].mean(0); rel=float((xc.T@Z).norm()/(xc.norm()*Z.norm())); assert rel<1e-5,(r,rel); inj_proj[r]=rel
                J[r]=(Z@torch.as_tensor(Q,device=DEV)).float().cpu().numpy(); del Z,xc
            jvar=varmean(J); assert jvar>0
            maps={s:segment_map(Y[s],gen) for s in ss}; D={s:apply_map(Y[s],maps[s]) for s in ss}; v={s:varmean(D[s]) for s in ss}
        else: D=Y
        floor_maps=[{s:segment_map(D[s],rng(33,rep,k,i)) for i,s in enumerate(ss)} for k in range(20)]
        rows=[]; diagnostics={}
        for rho in RHO if direction=='fwd' else [0]:
            Ysim=D if rho==0 else {s:{r:(D[s][r]+np.sqrt(rho/(1-rho)*v[s]/jvar)*J[r]).astype('f') for r in rr} for s in ss}
            if direction=='rev' and rev_fixed is not None: taus,actual,nv,ortho=rev_fixed
            else:
                taus,actual=fixed_retrieval(Ysim,ss,P,C,refs); nv,ortho=nested(base,A,pr,Ysim,ss,alpha0,alpha1)
                if direction=='rev': rev_fixed=(taus,actual,nv,ortho)
            corr=floor_retrieval(Ysim,ss,P,C,refs,taus,floor_maps,actual)
            for method,vals in [(METHODS[0],actual),(METHODS[1],corr),*nv.items()]:
                rows.append({'repeat':rep,'background':bgname,'strength':1,'rho':rho,'amount':'all','method':method,'subject_scores':vals,**decision([vals[s] for s in ss],idx)})
            diagnostics[str(rho)]={'tau_indices':taus,'za_projection':ortho}
            print('R1',bgname,rep,rho,flush=True); del Ysim; gc.collect()
        dump(path,{'repeat':rep,'rows':rows,'donor_maps':maps,'projection':inj_proj,'spatial_weights':None if Q is None else Q.tolist(),'diagnostics':diagnostics})
        if direction=='fwd': del D,J

def add_relative(d):
    # Overall delta divided by overall baseline R2, not a ratio of incompatible metrics.
    d=dict(d); d['relative_delta_r2']=d['delta_r2']/d['r2_m0'] if d['r2_m0']!=0 else None; return d

def r3(a):
    out=Path(a.out); old=Path(a.old); ss,Y,F,_,lens=load(a.direction)
    A={r:lagged(f) for r,f in F.items()}; base=CV(A); pr=make_projector(base); total={r:sum(Y[s][r] for s in ss) for r in A}
    lang=old/'linguistic'/a.direction; ZB={}
    for r in A:
        with np.load(lang/f'run-{r:02d}.npz') as d: v=d['Z'][:lens[r]]
        assert v.shape==(lens[r],2) and np.isfinite(v).all(); ZB[r]=lagged(v)
    dump(out/'design.json',{'subjects':ss,'direction':a.direction,'methods':['ZA_perp','ZB'],'cv':'P2 v1 outer LORO, inner deterministic 3-fold, adaptive alpha, same grid','projection':'centered run-wise A with P3 v1 eigen cutoff, no ZA_perp rescaling','ZB':'original v1 linguistic arrays, reverse annotation time reversal inherited','relative':'overall delta_r2 / overall r2_m0, negative denominators retained, exact zero undefined','conditions':['real','noise','prediction_only']})
    for s in ss:
        p=out/f'{s}.json'; prior=read(p) if p.exists() else {}
        todo=[k for k in ['ZA_perp','ZB'] if k not in prior]
        if not todo: continue
        N={r:rng(21,int(s.split('-')[-1]),r).normal(size=Y[s][r].shape).astype('f') for r in A}; targets={'real':Y[s],'noise':N}; fits={k:base.fit(v) for k,v in targets.items()}; _,_,co=fits['real']
        for kind in todo:
            rel={}
            if kind=='ZA_perp':
                Z={}
                for r in A:
                    v,x=project(base,pr,r,z((total[r]-Y[s][r])/(len(ss)-1))); Z[r]=v.float().cpu().numpy(); rel[r]=x
            else: Z=ZB
            plus=CV({r:np.column_stack([A[r],Z[r]]) for r in A}); rows={}
            for label,V in targets.items():
                p0,aa,_=fits[label]; p1,bb,_=plus.fit(V); rows[label]=add_relative({**metrics(V,p0,p1),'alpha_m0':aa,'alpha_m1':bb}); del p1
            q0={}; q1={}; null={}; aa={}; bb={}
            for r in A:
                w,b=co[r]; V={t:base.predict(t,w,b) for t in A}; st0=base.stat(V); st1=plus.stat(V); tr=[t for t in A if t!=r]; x=base.choose(tr,st0); y=plus.choose(tr,st1); u,i=base.coeff(tr,st0,x); v,j=plus.coeff(tr,st1,y); q0[r]=base.predict(r,u,i); q1[r]=plus.predict(r,v,j); null[r]=V[r]; aa[r]=x; bb[r]=y
            rows['prediction_only']=add_relative({**metrics(null,q0,q1),'alpha_m0':aa,'alpha_m1':bb}); rows['projection_relative_cross_norm']=rel; prior[kind]=rows; dump(p,prior); del plus; gc.collect(); torch.cuda.empty_cache(); print('R3',a.direction,s,kind,flush=True)
    result={}
    for kind in ['ZA_perp','ZB']:
        result[kind]={}
        for label in ['real','noise','prediction_only']:
            rows={s:read(out/f'{s}.json')[kind][label] for s in ss}; result[kind][label]={}
            for metric in ['channel_mean_delta','r2_m0','delta_r2','relative_delta_r2']:
                vals={s:d[metric] for s,d in rows.items()}; valid=[x for x in vals.values() if x is not None]; result[kind][label][metric]={'subject':vals,**(summary(valid) if valid else {'mean':None,'ci95_conditional':None,'n':0})}
    dump(out/'summary.json',result)

def aggregate(a):
    out=Path(a.out); rows=[]; result=[]
    for bg,rhos in [('shuffled',RHO),('reverse_real',[0])]:
        seen=set()
        for p in sorted((out/bg).glob('shard_*/repeat_*.json')):
            d=read(p); assert d['repeat'] not in seen; seen.add(d['repeat']); assert len(d['rows'])==len(rhos)*4; rows+=d['rows']
        assert seen==set(range(50)),(bg,sorted(set(range(50))-seen))
        for rho,m in itertools.product(rhos,METHODS):
            q=[v for v in rows if (v['background'],v['rho'],v['method'])==(bg,rho,m)]; assert len(q)==50
            k=sum(v['detected'] for v in q); I=binomtest(k,50).proportion_ci(method='wilson') if bg=='shuffled' else None
            result.append({'background':bg,'rho':rho,'method':m,'detections':k,'n':50,'rate':k/50,'ci_low':float(I.low) if I else None,'ci_high':float(I.high) if I else None,'interpretation':'conditional simulation FPR/power' if bg=='shuffled' else 'fixed reverse quasi-null; descriptive only'})
    dump(out/'summary.json',result)
    with (out/'rates.csv').open('w') as f: w=csv.DictWriter(f,fieldnames=list(result[0])); w.writeheader(); w.writerows(result)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.5))
    for m in METHODS:
        q=[x for x in result if x['background']=='shuffled' and x['method']==m]; v=np.array([x['rate'] for x in q]); ax.errorbar(range(len(q)),v,yerr=np.maximum(0,[v-np.array([x['ci_low'] for x in q]),np.array([x['ci_high'] for x in q])-v]),marker='o',capsize=3,label=m)
    ax.set(xticks=range(len(RHO)),xticklabels=[f'{100*x:g}%' for x in RHO],xlabel='Nominal injected variance fraction',ylabel='Detection rate (0% = FPR)',ylim=(0,1.05)); ax.axhline(.05,ls='--',color='gray'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/'figure6.png',dpi=200); fig.savefig(out/'figure6.pdf'); plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['r1','r3','aggregate']); p.add_argument('--direction',choices=['fwd','rev'],default='fwd'); p.add_argument('--out',required=True); p.add_argument('--old',required=True); p.add_argument('--start',type=int,default=0); p.add_argument('--stop',type=int,default=50); a=p.parse_args(); globals()[a.stage](a)
