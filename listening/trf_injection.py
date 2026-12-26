"""E9: paired simulation, known orthogonal stimulus component, real donor EEG.
This implements the plan's 50 repetitions and two acoustic strengths. The temporal
random feature design is held fixed across repetitions; donor mappings and spatial
weights are redrawn. Results are conditional on this design and dataset.
"""
import numpy as np
import torch, gc, json, csv
from pathlib import Path
from scipy.stats import binomtest
from sklearn.metrics import roc_curve, roc_auc_score
from audio import (load, lagged, Ridge, candidates, make_refs, donor, emb, score,
                   dump, SEED, r2)

RHOS=[0,.001,.005,.01,.05]
STRENGTHS=[1.,2.]
REPS=50

def varmean(Y):
    return float(sum(np.square(y-y.mean(0),dtype=np.float64).sum() for y in Y.values()) / sum(y.size for y in Y.values()))

def decision(x,indices):
    x=np.asarray(x); boot=x[indices].mean(1); return {'score':float(x.mean()),'ci90':np.quantile(boot,[.05,.95]).tolist(),'lower_one_sided95':float(np.quantile(boot,.05)),'detected':bool(np.quantile(boot,.05)>0)}

def e9(args):
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); dev=torch.device('cuda:0'); subs,raw,feat,cov,lens=load('fwd'); C=candidates(cov)
    calibration=subs[:3]; test=subs[3:]; refs=make_refs(test,len(test)-1,SEED)
    A={r:lagged(f) for r,f in feat.items()}; m0=Ridge(A,dev)
    # Fix an acoustic response from independent participants; no simulated participant
    # is used in the calibration mapping. Fit using a centered full-run ridge model.
    Cal={r:np.mean([raw[s][r] for s in calibration],axis=0) for r in feat}; cs=m0.stats(Cal); mx=m0.sxt/m0.nt; my=sum(v[0] for v in cs.values())/m0.nt; G=m0.gt-m0.nt*np.outer(mx,mx); H=sum(v[1] for v in cs.values())-m0.nt*np.outer(mx,my)
    alpha=float(max(np.diag(G).mean()*.01,1e-8)); W=np.linalg.solve((G+G.T)/2+alpha*np.eye(len(G)),H); intercept=my-mx@W; P={r:m0.predict(r,W,intercept) for r in feat}
    # Synthetic feature design: 4 independently drawn segment-specific values,
    # projected orthogonally to the complete lagged acoustic design + intercept.
    rng=np.random.default_rng(SEED+900); Z={}; projection={}
    for r,x in m0.X.items():
        n=len(x); random=np.repeat(rng.normal(size=((n+299)//300,4)),300,axis=0)[:n]; v=torch.as_tensor(random,dtype=torch.float64,device=dev); xm=x.mean(0); xc=x-xm; vc=v-v.mean(0); g=xc.T@xc; h=xc.T@vc; l,U=eigh_cpu(g); cut=max(float(l.max())*1e-10,1e-10); keep=l>cut; w=U[:,keep]@((U[:,keep].T@h)/l[keep,None]); zz=vc-xc@w; zz=zz/zz.std(0,unbiased=False).clamp_min(1e-10); cross=xc.T@zz; rel=float((cross.norm()/max(float(xc.norm()*zz.norm()),1e-20)).item()); assert rel<1e-5,(r,rel); Z[r]=zz.float().cpu().numpy(); projection[str(r)]=rel; del xc,g,h,l,U,w,zz,vc,v,cross
    m1=Ridge({r:np.column_stack([A[r],Z[r]]) for r in A},dev)
    # Use exactly the same cross-run GCV as E2/E3. 50 reps × 2 × 5 conditions.
    # Predicted acoustic component and orthogonal design are fixed, while the donor
    # mappings and shared spatial weights are redrawn for every replicate.
    dump(out/'design.json',{'calibration_subjects':calibration,'simulated_subjects':test,'acoustic_strengths':STRENGTHS,'rho':RHOS,'repeats':REPS,'seed':SEED,'projection_relative_cross_norm':projection,'alpha_calibration':alpha,'references':refs,'limitations':['conditional on fixed 4-dimensional temporal design and independent calibration acoustic mapping','nominal signal-to-background variance ratio rho/(1-rho), actual covariance with donor can change total variance','cross-run donor wrap may create joins','known signal predictors supplied to nested model as a positive control; not proof that arbitrary unknown semantic information can be detected','bootstrap on fixed overlapping templates; not independent population inference']})
    np.savez_compressed(out/'injected_design.npz',**{f'Z_{r}':z for r,z in Z.items()})
    indices=np.random.default_rng(SEED+901).integers(0,len(test),(5000,len(test)))
    start=getattr(args,"rep_start",0); stop=getattr(args,"rep_stop",REPS)
    assert 0<=start<stop<=REPS
    allrows=[]
    for rep in range(start,stop):
        p=out/f'repeat_{rep:02d}.json'
        if p.exists():
            old=json.loads(p.read_text()); assert len(old['rows'])==len(RHOS)*len(STRENGTHS)*2; allrows.extend(old['rows']); continue
        rrng=np.random.default_rng(SEED+10000+rep); Q=rrng.normal(size=(4,128)); J={r:(Z[r]@Q).astype(np.float32) for r in Z}; jvar=varmean(J); assert jvar>0
        donors={}; maps={}
        for s in test: donors[s],maps[s]=donor(raw[s],rrng)
        # Precompute acoustic backgrounds. Each synthetic data condition is paired
        # across both estimators and uses the same donor and spatial draw.
        rows=[]
        for c in STRENGTHS:
            bg={s:{r:donors[s][r]+c*P[r] for r in A} for s in test}; v={s:varmean(bg[s]) for s in test}
            for rho in RHOS:
                residual={}; delta=[]; scales={}; r2s={}
                for s in test:
                    amp=float(np.sqrt((rho/(1-rho))*v[s]/jvar)); scales[s]=amp; Y={r:(bg[s][r]+amp*J[r]).astype(np.float32) for r in A}
                    p0,a0,_=m0.fit(Y); p1,a1,_=m1.fit(Y); r0=r2([Y[r] for r in A],[p0[r] for r in A]); r1=r2([Y[r] for r in A],[p1[r] for r in A]); delta.append(r1-r0); r2s[s]={'m0':r0,'m1':r1,'alpha_m0':a0,'alpha_m1':a1}; residual[s]={r:__import__('audio').epoch(Y[r]-p0[r]) for r in A}; del Y,p0,p1
                old=score(residual,refs,C); b=[old['subject_bits'][s] for s in test]; nested=decision(delta,indices); original=decision(b,indices)
                for method,metric,values in [('subtraction_retrieval',original,b),('nested_TRF',nested,delta)]: rows.append({'repeat':rep,'acoustic_strength':c,'rho':rho,'method':method,**metric,'subject_scores':dict(zip(test,values)),'signal_scale_by_subject':scales,'nested_r2_details':r2s if method=='nested_TRF' else None})
                print('E9',rep,c,rho,original['score'],nested['score'],flush=True); del residual
            del bg
        dump(p,{'repeat':rep,'donor_maps':maps,'spatial_weights':Q.tolist(),'rows':rows}); allrows.extend(rows); del donors; gc.collect(); torch.cuda.empty_cache()
    dump(out/"shard_complete.json",{"start":start,"stop":stop,"repeats":len(allrows)//20})
    if start==0 and stop==REPS: summarize(out,allrows)

def aggregate(out):
    out=Path(out); allrows=[]; seen=set()
    for p in sorted(out.glob("shard_*/repeat_*.json")):
        d=json.loads(p.read_text()); rep=d["repeat"]; assert rep not in seen; seen.add(rep); assert len(d["rows"])==20; allrows.extend(d["rows"])
    assert seen==set(range(REPS)),f"missing E9 repeats {sorted(set(range(REPS))-seen)}"
    summarize(out,allrows)

def summarize(out,allrows):
    summary=[]; rocs=[]
    for c in STRENGTHS:
        for method in ['subtraction_retrieval','nested_TRF']:
            null=[v for v in allrows if v['acoustic_strength']==c and v['method']==method and v['rho']==0]
            for rho in RHOS:
                a=[v for v in allrows if v['acoustic_strength']==c and v['method']==method and v['rho']==rho]; k=sum(v['detected'] for v in a); interval=binomtest(k,len(a)).proportion_ci(confidence_level=.95,method='wilson'); summary.append({'acoustic_strength':c,'method':method,'rho':rho,'detections':k,'n':len(a),'rate':k/len(a),'wilson95':[interval.low,interval.high]})
                if rho>0:
                    scores=[v['score'] for v in null+a]; labels=[0]*len(null)+[1]*len(a); fpr,tpr,th=roc_curve(labels,scores); rocs.append({'acoustic_strength':c,'method':method,'rho':rho,'auc_descriptive':float(roc_auc_score(labels,scores)),'fpr':fpr.tolist(),'tpr':tpr.tolist(),'thresholds':[float(v) if np.isfinite(v) else None for v in th]})
    dump(out/'E9.json',{'summary':summary,'roc':rocs,'interpretation':'rho=0 is empirical FPR; rho>0 is power. One-sided percentile bootstrap lower 5% > 0. ROC is descriptive; no equivalence claim from overlapping CIs.'})
    with (out/'rates.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for c in STRENGTHS:
        fig,ax=plt.subplots(figsize=(6,4))
        for m in ['subtraction_retrieval','nested_TRF']:
            q=[x for x in summary if x['acoustic_strength']==c and x['method']==m]; rates=np.array([x['rate'] for x in q]); bounds=np.array([x['wilson95'] for x in q]); ax.errorbar(np.arange(len(q)),rates,yerr=np.maximum(0,np.stack([rates-bounds[:,0],bounds[:,1]-rates])),marker='o',capsize=3,label=m)
        ax.set(xticks=np.arange(len(RHOS)),xticklabels=[str(r*100)+'%' for r in RHOS],xlabel='Nominal injected variance fraction',ylabel='Detection rate',ylim=(0,1.05)); ax.axhline(.05,ls='--',color='gray'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'figure6_strength{c:g}.pdf'); plt.close(fig)

def eigh_cpu(g):
    from scipy.linalg import eigh
    l,U=eigh(g.cpu().numpy(),check_finite=False); return torch.as_tensor(l,device=g.device),torch.as_tensor(U,device=g.device)
