"""X2: import byte-for-byte original EA4/EA5 wrappers; only output paths and new seed/rho dispatch differ."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import argparse,csv,hashlib,json,subprocess,sys,shutil,os
from collections import Counter
from pathlib import Path
import numpy as np
import ea4_original as ea4, ea5_original as ea5
H=_paths.WORK;V=H/'followup';R=V/'EA_followup_1214';O=R/'EA_seeds5_1217';F=V/'EA_full_1214'
NEW=(312,2026,3407);SEEDS=(42,123,*NEW);MODES=('eeg','shuffle');KINDS={'aligned01':.01,'aligned03':.03,'aligned10':.1,'aligned30':.3,'unaligned30':.3}
def sha(p):return ea4.sha(p)
def get(p):return json.loads(p.read_text())
def dump(p,d):ea4.write(p,d)
def oldroot(k):return R/('EA4_aligned_1215' if k=='aligned30' else 'EA5a_unaligned_1215' if k=='unaligned30' else 'EA5b_dose_1215')
def root(k,s):return oldroot(k) if s in (42,123) else O/k
def runpath(k,s,m):return F/'runs'/f'rho0_{m}_seed{s}' if k=='zero' else root(k,s)/'runs'/f'rho{KINDS[k]:g}_{m}_seed{s}'
def designpath(k,s):return root(k,s)/'designs'/(f'seed{s}' if k=='aligned30' else f'rho{KINDS[k]:g}_seed{s}')/'design.json'
def validate(k,s,m):
 p=runpath(k,s,m);assert (p/'COMPLETE').is_file(),p
 r=get(p/'run_report.json');met=get(p/'metrics.json');assert r['seed']==s and r['mode']==m and r['prediction_sha256']==sha(p/'predictions.csv'),p
 assert met['retrieval_candidates']==51 and not met['teacher_forcing_eval'] and len(met['history'])==1,p
 if k=='zero':
  assert float(r['rho'])==0 and r['legacy_byte_identical'] is True,p
  old=H/'bart_adapter/results/final'/f'{m}_seed{s}'/'predictions.csv'
  assert sha(old)==sha(p/'predictions.csv'),('R10/legacy zero SHA mismatch',p)
 else:
  d=designpath(k,s);q=get(d);assert r['design_sha256']==sha(d) and r['metrics_sha256']==sha(p/'metrics.json'),p
  assert q['seed']==s and float(q['rho'])==KINDS[k] and q['source_sha256']==ea4.SH
  assert q['wrapper_sha256']==sha(Path(ea4.__file__ if k=='aligned30' else ea5.__file__)),p
  assert all(v['projection_cosine']>=.9 for v in q['alignment'].values()) if k!='unaligned30' else all(abs(v['projection_cosine'])<.1 for v in q['alignment'].values())
  assert abs(q['diagnostics']['train']['eeg']['component_ratio']-KINDS[k])<(.00005 if k=='aligned30' else .001)
  assert q['diagnostics']['train']['eeg']['nuisance_cross_norm']<1e-6
  assert abs(r['actual_train_rho']-q['diagnostics']['train'][m]['component_ratio'])<1e-10
 return p,r,met
def preflight():
 assert sha(Path(ea4.__file__))=='ac44385a165f9c6aa4f54cfd998b755d01c45eb79490ddbde99a309ba4cda2a7'
 assert sha(Path(ea5.__file__))=='6b260d83d8c55e0aeb3d8ee559339f43387d3466960f909576aeb7d732304556'
 a=ea4.load();manifest=[]
 for s in SEEDS:
  f,m,dest,d,z=a.checked(s);assert d['seed']==s
  for mode in MODES:
   p,r,me=validate('zero',s,mode);manifest.append({'seed':s,'condition':'zero','mode':mode,'path':str(p),'sha256':sha(p/'predictions.csv'),'design_sha256':sha(dest/'design.json')})
  if s in (42,123):
   for k in KINDS:
    for mode in MODES:
     p,r,me=validate(k,s,mode);manifest.append({'seed':s,'condition':k,'mode':mode,'path':str(p),'sha256':sha(p/'predictions.csv'),'design_sha256':sha(designpath(k,s))})
 return manifest
def runone(k,s,mode):
 assert s in NEW and k in KINDS and mode in MODES
 if k=='aligned30':ea4.O=O/k;ea4.run(s,mode)
 else:
  ea5.O=O/k;ea5.OLD=O/'aligned30';ea5.RHO=KINDS[k];ea5.STAGE='EA5a' if k=='unaligned30' else 'EA5b';ea5.run(s,mode)
 validate(k,s,mode)
def aggregate():
 # Same sentence/subject-paired corpus BLEU1 and retrieval statistics as old wrappers.
 kinds=['zero',*KINDS];A=[];rows=[];keys=None
 def f1(h,q):return 2*sum((h&q).values())/max(1,sum(h.values())+sum(q.values()))
 for s in SEEDS:
  ss=[]
  for k in kinds:
   mm=[]
   for mode in MODES:
    p,r,met=validate(k,s,mode)
    with (p/'predictions.csv').open(newline='') as fp:ls=sorted(csv.DictReader(fp),key=lambda t:(t['subject'],t['reference']))
    kk=[(t['subject'],t['reference']) for t in ls];assert len(kk)==len(set(kk))==602
    if keys is None:keys=kk;refs=sorted({v for _,v in keys});assert len(refs)==51;cand=[Counter(v.lower().split()) for v in refs]
    assert kk==keys
    aa=[]
    for x in ls:
     h=Counter(x['prediction'].lower().split());q=Counter(x['reference'].lower().split());sc=np.array([f1(h,c) for c in cand]);v=sc[refs.index(x['reference'])];ties=(sc==v).sum();gt=(sc>v).sum()
     aa.append([sum((h&q).values()),sum(h.values()),sum(q.values()),f1(h,q),float(gt==0)/ties,1+gt+(ties-1)/2])
    x=np.array(aa);z=x.sum(0);bl=100*z[0]/max(1,z[1])*min(1,np.exp(1-z[2]/max(1,z[1])));assert np.allclose([bl,*x[:,3:].mean(0)],[met[v] for v in ('bleu1','token_f1','retrieval_top1','retrieval_mean_rank')],atol=1e-10)
    align={} if k=='zero' else get(designpath(k,s))['alignment'];rows.append(dict(seed=s,kind=k,rho=KINDS.get(k,0),mode=mode,bleu1=met['bleu1'],token_f1=met['token_f1'],retrieval_top1=met['retrieval_top1'],mean_rank=met['retrieval_mean_rank'],val_loss=met['history'][-1]['val_loss'],unique_predictions=len({t['prediction'] for t in ls}),actual_train_rho=r.get('actual_train_rho',0),actual_test_rho=r.get('actual_test_rho',0),train_alignment_cosine=align.get('train',{}).get('projection_cosine'),val_alignment_cosine=align.get('val',{}).get('projection_cosine'),test_alignment_cosine=align.get('test',{}).get('projection_cosine'),prediction_sha256=sha(p/'predictions.csv')));mm.append(x)
   ss.append(mm)
  A.append(ss)
 A=np.array(A);assert A.shape==(5,6,2,602,6)
 su,si=np.unique([k[0] for k in keys],return_inverse=True);st,ti=np.unique([k[1] for k in keys],return_inverse=True)
 def metric(a,w):
  z=(a*w[None,None,None,:,None]).sum(3);b=100*z[...,0]/np.maximum(1,z[...,1])*np.minimum(1,np.exp(1-z[...,2]/np.maximum(1,z[...,1])));return np.concatenate([b[...,None],z[...,3:]/w.sum()],axis=-1).mean(0)
 point=metric(A,np.ones(len(keys)));rng=np.random.default_rng(20261215);boot=[]
 while len(boot)<5000:
  w=np.bincount(rng.integers(len(su),size=len(su)),minlength=len(su))[si]*np.bincount(rng.integers(len(st),size=len(st)),minlength=len(st))[ti]
  if w.sum():boot.append(metric(A[rng.integers(5,size=5)],w))
 B=np.stack(boot);G=point[:,0]-point[:,1];D=B[:,:,0]-B[:,:,1]
 def stat(x,b):return dict(mean=x.tolist(),ci95=np.quantile(b,[.025,.975],axis=0).tolist())
 res={k:dict(conditions={m:stat(point[i,j],B[:,i,j]) for j,m in enumerate(MODES)},eeg_minus_shuffle=stat(G[i],D[:,i]),increment_from_zero=stat(G[i]-G[0],D[:,i]-D[:,0]),gap_vs_aligned30=stat(G[i]-G[4],D[:,i]-D[:,4])) for i,k in enumerate(kinds)}
 with (O/'results.csv').open('x') as fp:w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 # Direct route comparison, not a difference of significance decisions.
 names=['BLEU1','TokenF1','Top1_fraction','MeanRank'];route=G[4]-G[5];route_boot=D[:,4]-D[:,5];route_ci=np.quantile(route_boot,[.025,.975],axis=0)
 route_rows=[];seed_vals=np.stack([metric(A[i:i+1],np.ones(len(keys))) for i in range(len(SEEDS))]);seed_gaps=seed_vals[:,:,0]-seed_vals[:,:,1]
 for j,name in enumerate(names):
  route_rows.append(dict(scope='pooled',seed='',metric=name,aligned_gap=float(G[4,j]),unaligned_gap=float(G[5,j]),D_route=float(route[j]),ci_low=float(route_ci[0,j]),ci_high=float(route_ci[1,j])))
  for i,s in enumerate(SEEDS):
   a=float(seed_gaps[i,4,j]);b=float(seed_gaps[i,5,j]);route_rows.append(dict(scope='seed',seed=s,metric=name,aligned_gap=a,unaligned_gap=b,D_route=a-b,ci_low='',ci_high=''))
 with (O/'route_contrast.csv').open('x') as f:w=csv.DictWriter(f,fieldnames=list(route_rows[0]));w.writeheader();w.writerows(route_rows)
 dump(O/'summary.json',dict(seeds=SEEDS,new_runs=30,zero_runs_reused=10,original_oracle_runs_reused=20,metrics=names,bootstrap='5000 crossed paired seed/subject/sentence; conditional on fixed split and donor maps; exploratory',results=res,primary_route_contrast='(EEG-shuffle aligned30) - (EEG-shuffle unaligned30)',D_route=stat(route,route_boot)))
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,ax=plt.subplots();ci=np.quantile(D[:,:,2],[.025,.975],axis=0);ax.errorbar(range(len(kinds)),G[:,2]*100,yerr=np.maximum(0,np.stack([G[:,2]-ci[0],ci[1]-G[:,2]])*100),fmt='o',capsize=4);ax.axhline(0,color='gray');ax.set_xticks(range(len(kinds)),kinds,rotation=25);ax.set_ylabel('Matched minus shuffled retrieval (pp)');fig.tight_layout();fig.savefig(O/'retrieval_gap.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots();ax.axhline(0,color='gray',lw=.8);ax.plot(SEEDS,100*seed_gaps[:,4,2],'o-',label='Aligned 30%');ax.plot(SEEDS,100*seed_gaps[:,5,2],'s-',label='Unaligned 30%');ax.plot(SEEDS,100*(seed_gaps[:,4,2]-seed_gaps[:,5,2]),'^--',label='Direct route difference');ax.set_xscale('linear');ax.set_xticks(SEEDS);ax.set_ylabel('Retrieval contrast (pp)');ax.set_xlabel('Training seed');ax.legend();fig.tight_layout();fig.savefig(O/'seed_route_contrast.png',dpi=180);plt.close(fig)
 dump(O/'COMPLETE.json',dict(execution_status='COMPLETE',new_runs=30,seeds=SEEDS,scientific_validation='PENDING'))
def main():
 if len(sys.argv)>1 and sys.argv[1]=='one':runone(sys.argv[2],int(sys.argv[3]),sys.argv[4]);return
 assert not O.exists(),('preserve existing output',O)
 assert shutil.disk_usage(R).free>=50*1024**3,'Need 50 GiB minimum'
 manifest=preflight();O.mkdir();(O/'logs').mkdir();dump(O/'design.json',dict(seeds=SEEDS,new_seeds=NEW,conditions=KINDS,modes=MODES,epochs=1,lr=2e-5,batch_size=16,reused=manifest,original_wrappers={v:sha(Path(w.__file__)) for v,w in [('EA4',ea4),('EA5',ea5)]}))
 for s in NEW:
  for k in ['aligned30','aligned01','aligned03','aligned10','unaligned30']:
   for mode in MODES:
    name=f'{k}_{mode}_seed{s}';print('RUNNING',name,flush=True)
    with (O/'logs'/f'{name}.log').open('x') as fp:subprocess.run([sys.executable,'-u',__file__,'one',k,str(s),mode],stdout=fp,stderr=subprocess.STDOUT,check=True)
    validate(k,s,mode);print('FINISHED',name,flush=True)
 aggregate();print('X2 COMPLETE',O,flush=True)
if __name__=='__main__':main()
