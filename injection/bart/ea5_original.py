import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import csv, hashlib, importlib.util, json, os, subprocess, sys, threading, traceback
from collections import Counter
from pathlib import Path
import numpy as np
H=_paths.WORK; C=H/'stage'; V=H/'followup'; R=V/'EA_followup_1214'; O=R/'EA4_aligned_1215'; SRC=_paths.code('train_bart_final.py'); PREV=_paths.code('EA_followup_1214_gpu67.py')
P=('train','val','test'); SEEDS=(42,123); MODES=('eeg','shuffle'); RHO=.3; STAGE='EA5a'; OLD=R/'EA4_aligned_1215'
def configure(stage,rho):
 global O,RHO,STAGE
 STAGE=stage;RHO=float(rho);O=R/('EA5a_unaligned_1215' if stage=='EA5a' else 'EA5b_dose_1215')
 assert (stage=='EA5a' and RHO==.3) or (stage=='EA5b' and RHO in (.01,.03,.1))
SH='3099f2d2c37cb58e074158b18cb35420a06cde91459860368af4a66bc0a9ab74'; PH='eb6089cd69762d7fb212ff4aa864ebc3a82cc967fbaac3f37e0d8b18743059e9'
ENV={**os.environ,'CUDA_DEVICE_ORDER':'PCI_BUS_ID','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4'}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def get(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False));t.replace(p)
def load():
 assert sha(SRC)==SH and sha(PREV)==PH,'source mismatch'
 spec=importlib.util.spec_from_file_location('ea_previous',PREV); a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);a.load()
 d=get(R/'EA3_fixed_1215/COMPLETE.json');assert d['runs']==16 and d['epoch_evaluations']==48 and d['execution_status']=='COMPLETE'
 return a
def dest(seed,mode):return O/'runs'/f'rho{RHO:g}_{mode}_seed{seed}'
def baseline(seed,mode,kind):return (V/'EA_full_1214' if kind=='zero' else R/'EA2')/'runs'/f'rho{"0" if kind=="zero" else "0.3"}_{mode}_seed{seed}'
def patch(s,t):
 edits=[('class AuditDataset(Dataset):','gate(data, donors, em, es)\n\nclass AuditDataset(Dataset):'),('eeg = normalize(r["eeg"], em, es)','eeg = inject(normalize(r["eeg"], em, es), r, self.phase, i)'),('eeg = normalize(donor["eeg"], em, es)','eeg = inject(normalize(donor["eeg"], em, es), donor, self.phase, self.mapping[i])'),('model = AuditModel().to(device)','model = AuditModel().to(device)\nprepare_oracle(model, tok, data, donors, em, es)'),('out = ROOT / "results" / args.tag / f"{args.mode}_seed{args.seed}"',f'out = Path({str(t)!r})')]
 for x,y in edits:assert s.count(x)==1,('patch mismatch',x);s=s.replace(x,y)
 return s

def run(seed,mode):
 import torch,random
 a=load();f,m,path,d,z=a.checked(seed);m.SEED=seed;t=dest(seed,mode);assert not t.exists();design=O/'designs'/f'rho{RHO:g}_seed{seed}';state={}
 def gate(data,donors,em,es):
  assert np.array_equal(em,z['mu']) and np.array_equal(es,z['sd'])
  for p in P:
   ids,mp=donors[p];assert np.array_equal(ids,z[p+'_eligible']) and np.array_equal([mp[i] for i in ids],z[p+'_donors'])
 def prepare_oracle(model,tok,data,donors,em,es):
  # Preserve original training RNG; no model parameter is modified.
  rs=random.getstate();nr=np.random.get_state();cr=torch.get_rng_state();gr=torch.cuda.get_rng_state_all()
  try:
   w=model.projection.weight.detach().cpu().numpy()[:,:2520].copy();emb=model.bart.get_input_embeddings().weight.detach();assert w.shape==(768,2520) and emb.shape[1]==768
   wh=hashlib.sha256(w.tobytes()).hexdigest();eh=hashlib.sha256(emb.cpu().numpy().tobytes()).hexdigest()
   prior=get(OLD/'designs'/f'seed{seed}'/'design.json');assert prior['projection_sha256']==wh and prior['embedding_sha256']==eh and prior['base_keys_sha256']==d['keys_sha256'] and prior['base_design_sha256']==sha(path/'design.json')
   if mode=='shuffle':
    q=get(design/'design.json');assert q['projection_sha256']==wh and q['embedding_sha256']==eh and q['base_keys_sha256']==d['keys_sha256'] and q['wrapper_sha256']==sha(__file__)
    for p in P:
     fp=design/f'{p}_component.npy';assert sha(fp)==q['component_sha256'][p];state[p]=np.load(fp,mmap_mode='r')
    state['amp']=q['amplitude'];return
   assert not design.exists();design.mkdir(parents=True)
   vocab=d['vocabulary'];ix={v:i for i,v in enumerate(vocab)};assert len(ix)==len(vocab)
   # One EEG word slot per word: mean of the pretrained BART BPE embeddings, prefix-space convention.
   token_ids=tok([' '+v for v in vocab],add_special_tokens=False)['input_ids'];assert all(token_ids)
   E=np.stack([emb[ids].mean(0).cpu().numpy() for ids in token_ids]).astype(np.float64)
   assert E.shape==(len(vocab),768) and np.isfinite(E).all();assert hashlib.sha256(E.tobytes()).hexdigest() == hashlib.sha256(np.load(OLD/'designs'/f'seed{seed}'/'vocab_embeddings.npy',allow_pickle=False).tobytes()).hexdigest() if (OLD/'designs'/f'seed{seed}'/'vocab_embeddings.npy').is_file() else token_ids==prior['token_ids'];np.save(design/'vocab_embeddings.npy',E)
   D={p:z[p+'_design'].astype(np.float64) for p in P};K={}
   for p in P:
    k=np.zeros((len(D[p]),768),dtype=np.float64);off=z[p+'_offsets']
    for i,row in enumerate(data[p]):
     lo,hi=off[i:i+2];tokens=[m.word(v) for v in row['text'].split()];assert hi-lo==len(tokens)
     active=D[p][lo:hi,0]!=0
     assert np.array_equal(active,np.array([v in ix for v in tokens])&np.asarray(row['observed'],bool))
     k[lo:hi][active]=E[[ix[v] for v,on in zip(tokens,active) if on]]
    K[p]=k
   idx=np.concatenate([np.arange(*z['train_offsets'][i:i+2]) for i in donors['train'][0]])
   idx=idx[D['train'][idx,0]!=0];B=np.linalg.lstsq(D['train'][idx],K['train'][idx],rcond=1e-10)[0]
   for p in P:
    active=D[p][:,0]!=0;K[p][active]-=D[p][active]@B
   # Right inverse of the existing initialized EEG projection, not a new trainable adapter.
   dev=emb.device; wt=torch.from_numpy(w).to(dev,dtype=torch.float64); Q=torch.linalg.solve(wt@wt.T,wt).cpu().numpy();assert Q.shape==(768,2520)
   if STAGE=='EA5a':
    # Fixed, independent isotropic random mixing; orthonormal rows before common dose scaling.
    rg=np.random.default_rng(20261215);mat=rg.standard_normal((2520,768));Q=np.linalg.qr(mat,mode='reduced')[0].T.copy();assert np.allclose(Q@Q.T,np.eye(768),atol=1e-10)
   else:
    oldq=np.load(OLD/'designs'/f'seed{seed}'/'alignment_parameters.npz',allow_pickle=False)['Q'];assert np.allclose(Q,oldq,rtol=1e-8,atol=1e-10);Q=oldq
   err=float(np.linalg.norm(Q@w.T-np.eye(768))/np.sqrt(768));assert STAGE=='EA5a' or err<1e-6,err
   # Mask-aware nuisance correction fitted on eligible observed train slots only.
   offs=z['train_offsets'];trainids=donors['train'][0];finite=np.concatenate([np.isfinite(data['train'][i]['eeg']) for i in trainids]);ii=np.concatenate([np.arange(*offs[i:i+2]) for i in trainids]);finite &= (D['train'][ii,0]!=0)[:,None]
   _,inv=np.unique(np.packbits(finite,axis=0).T.copy(),axis=0,return_inverse=True);inv=inv.reshape(-1);W=np.zeros((13,2520),np.float64)
   for g in np.unique(inv):
    cols=np.flatnonzero(inv==g);ok=finite[:,cols[0]];assert ok.any();W[:,cols]=np.linalg.lstsq(D['train'][ii][ok],K['train'][ii][ok],rcond=1e-10)[0]@Q[:,cols]
   del finite
   np.savez_compressed(design/'alignment_parameters.npz',Q=Q,W=W,B=B,projection=w)
   # Precompute actual masked raw-space component once, using GPU chunks. Save only injected components, not raw EEG.
   qt=torch.as_tensor(Q,dtype=torch.float64,device=dev);ww=torch.as_tensor(W,dtype=torch.float64,device=dev)
   alignment={};hashes={}
   for p in P:
    off=z[p+'_offsets'];ff=np.concatenate([np.isfinite(row['eeg']) for row in data[p]])
    fp=design/f'{p}_component.npy';arr=np.lib.format.open_memmap(fp,mode='w+',dtype='float32',shape=(len(D[p]),2520));dot=kk=yy=0.
    for lo in range(0,len(D[p]),512):
     hi=min(lo+512,len(D[p]));k=torch.as_tensor(K[p][lo:hi],device=dev);dv=torch.as_tensor(D[p][lo:hi],device=dev);j=(k@qt-dv@ww)*torch.as_tensor(ff[lo:hi],device=dev);arr[lo:hi]=j.float().cpu().numpy();y=j@wt.T;dot+=float((y*k).sum());kk+=float(k.square().sum());yy+=float(y.square().sum())
    arr.flush();del arr,ff;state[p]=np.load(fp,mmap_mode='r');hashes[p]=sha(fp);alignment[p]={'projection_cosine':dot/max(np.sqrt(kk*yy),1e-20),'relative_l2_error':np.sqrt(max(0,kk+yy-2*dot)/max(kk,1e-20)), 'projected_to_key_rms_ratio':float(np.sqrt(yy/max(kk,1e-20)))}
   write(design/'alignment_diagnostic.json',alignment)
   if STAGE=='EA5b':assert all(v['projection_cosine']>=.9 for v in alignment.values()),alignment
   else:assert all(abs(v['projection_cosine'])<.1 for v in alignment.values()),('unexpected random alignment',alignment)
   def moments(p,ids,amp=None):
    sx=np.zeros(2520);sj=sx.copy();xx=sx.copy();jj=sx.copy();xj=sx.copy();cross=np.zeros((13,2520));dn=jn=0.;n=0;off=z[p+'_offsets']
    for i in ids:
     lo,hi=off[i:i+2];raw=data[p][i]['eeg'];x=norm(raw,em,es).astype(np.float64);j=np.asarray(state[p][lo:hi],dtype=np.float64)
     if amp is not None:j=(x+amp*j).astype(np.float32).astype(np.float64)-x
     sx+=x.sum(0);sj+=j.sum(0);xx+=(x*x).sum(0);jj+=(j*j).sum(0);xj+=(x*j).sum(0);n+=len(x);dv=D[p][lo:hi];cross+=dv.T@j;dn+=float((dv*dv).sum());jn+=float((j*j).sum())
    vx=float(np.mean(xx/n-(sx/n)**2));vj=float(np.mean(jj/n-(sj/n)**2));cv=float(np.mean(xj/n-sx*sj/n**2));assert vx>0 and vj>0
    return dict(base_variance=vx,component_variance=vj,covariance=cv,component_ratio=vj/(vx+vj),combined_variance_ratio=vj/(vx+vj+2*cv),nuisance_cross_norm=float(np.linalg.norm(cross)/max(np.sqrt(dn*jn),1e-20)))
   mu,sd,norm=m.exact_normalizer(data);assert np.array_equal(mu,em) and np.array_equal(sd,es)
   base=moments('train',trainids);amp=float(np.sqrt(RHO/(1-RHO)*base['base_variance']/base['component_variance']));state['amp']=amp
   diagnostics={p:{mode:moments(p,ids if mode=='eeg' else [mp[i] for i in ids],amp) for mode in MODES} for p,(ids,mp) in donors.items()}
   tr=diagnostics['train']['eeg'];assert abs(tr['component_ratio']-RHO)<.001 and tr['nuisance_cross_norm']<1e-6,tr
   for p in P: alignment[p]['scaled_projected_to_key_rms_ratio']=amp*alignment[p]['projected_to_key_rms_ratio']
   report=dict(seed=seed,rho=RHO,amplitude=amp,embedding='facebook/bart-base pretrained shared input embeddings, mean BPE per lowercased train-vocab word with leading space',projection=('fixed seed 20261215 random orthonormal mixing' if STAGE=='EA5a' else 'EA4 right inverse, initial alignment only'),projection_sha256=wh,embedding_sha256=eh,unmasked_inverse_error=err,alignment=alignment,diagnostics=diagnostics,coverage=d['coverage'],base_keys_sha256=d['keys_sha256'],base_design_sha256=sha(path/'design.json'),component_sha256=hashes,wrapper_sha256=sha(__file__),source_sha256=SH,vocab_embeddings_sha256=sha(design/'vocab_embeddings.npy'),alignment_parameters_sha256=sha(design/'alignment_parameters.npz'),vocabulary=vocab,token_ids=token_ids)
   write(design/'design.json',report);print(STAGE,'DESIGN PASS',seed,alignment,diagnostics['test'],flush=True)
  finally:
   random.setstate(rs);np.random.set_state(nr);torch.set_rng_state(cr);torch.cuda.set_rng_state_all(gr)
 def inject(eeg,row,p,i):
  lo,hi=z[p+'_offsets'][i:i+2];j=state[p][lo:hi];assert j.shape==eeg.shape
  return (eeg+state['amp']*j.astype(np.float64)).astype(np.float32)
 src=patch(SRC.read_text(),t);sys.argv=[str(SRC),'--mode',mode,'--seed',str(seed),'--epochs','1','--batch-size','16','--lr','2e-5','--tag',STAGE];ns={'__file__':str(SRC),'__name__':'__main__','gate':gate,'inject':inject,'prepare_oracle':prepare_oracle};exec(compile(src,str(SRC),'exec'),ns)
 q=f.read(t/'predictions.csv');old=baseline(seed,mode,'zero');ref=f.read(old/'predictions.csv');assert [(r['subject'],r['reference']) for r in q]==[(r['subject'],r['reference']) for r in ref] and len(q)==602
 met=get(t/'metrics.json');assert met['retrieval_candidates']==51 and not met['teacher_forcing_eval'] and len(met['history'])==1
 report=get(design/'design.json');final=ns['model'].projection.weight.detach().cpu().numpy()[:,:2520];initial=np.load(design/'alignment_parameters.npz')['projection'];drift=float(np.linalg.norm(final-initial)/np.linalg.norm(initial));write(t/'run_report.json',dict(seed=seed,mode=mode,design_sha256=sha(design/'design.json'),prediction_sha256=sha(t/'predictions.csv'),metrics_sha256=sha(t/'metrics.json'),actual_train_rho=report['diagnostics']['train'][mode]['component_ratio'],actual_test_rho=report['diagnostics']['test'][mode]['component_ratio'],projection_relative_drift=drift,unique_predictions=len({r['prediction'] for r in q}),source_sha256=SH));(t/'COMPLETE').write_text('PASS\n')


def aggregate_stage(stage):
 configure(stage,.3 if stage=='EA5a' else .01)
 kinds=[('unaligned30',O,.3),('aligned30',OLD,.3)] if stage=='EA5a' else [('aligned01',O,.01),('aligned03',O,.03),('aligned10',O,.1),('aligned30',OLD,.3)]
 a=load();f=a.load();A=[];keys=None;rows=[]
 def f1(a,b):return 2*sum((a&b).values())/max(1,sum(a.values())+sum(b.values()))
 for seed in SEEDS:
  ss=[]
  for kind,root,rho in kinds:
   mm=[]
   for mode in MODES:
    t=root/'runs'/f'rho{rho:g}_{mode}_seed{seed}';assert (t/'COMPLETE').is_file();rep=get(t/'run_report.json');assert rep['prediction_sha256']==sha(t/'predictions.csv');p=sorted(f.read(t/'predictions.csv'),key=lambda r:(r['subject'],r['reference']));k=[(r['subject'],r['reference']) for r in p];assert len(k)==len(set(k))==602
    if keys is None:keys=k;refs=sorted({r for _,r in k});assert len(refs)==51;cand=[Counter(r.lower().split()) for r in refs]
    assert k==keys;aa=[]
    for r in p:
     h=Counter(r['prediction'].lower().split());q=Counter(r['reference'].lower().split());sc=np.array([f1(h,c) for c in cand]);v=sc[refs.index(r['reference'])];ties=(sc==v).sum();gt=(sc>v).sum();aa.append([sum((h&q).values()),sum(h.values()),sum(q.values()),f1(h,q),float(gt==0)/ties,1+gt+(ties-1)/2])
    x=np.array(aa);met=get(t/'metrics.json');zz=x.sum(0);bl=100*zz[0]/max(1,zz[1])*min(1,np.exp(1-zz[2]/max(1,zz[1])));assert np.allclose([bl,*x[:,3:].mean(0)],[met['bleu1'],met['token_f1'],met['retrieval_top1'],met['retrieval_mean_rank']],atol=1e-10)
    rows.append(dict(seed=seed,kind=kind,rho=rho,mode=mode,bleu1=met['bleu1'],token_f1=met['token_f1'],retrieval_top1=met['retrieval_top1'],mean_rank=met['retrieval_mean_rank'],val_loss=met['history'][-1]['val_loss'],unique_predictions=rep['unique_predictions'],actual_train_rho=rep['actual_train_rho'],actual_test_rho=rep['actual_test_rho']));mm.append(x)
   ss.append(mm)
  A.append(ss)
 A=np.array(A);su,si=np.unique([k[0] for k in keys],return_inverse=True);st,ti=np.unique([k[1] for k in keys],return_inverse=True)
 def metric(a,w):
  z=(a*w[None,None,None,:,None]).sum(3);b=100*z[...,0]/np.maximum(1,z[...,1])*np.minimum(1,np.exp(1-z[...,2]/np.maximum(1,z[...,1])));return np.concatenate([b[...,None],z[...,3:]/w.sum()],axis=-1).mean(0)
 point=metric(A,np.ones(len(keys)));rng=np.random.default_rng(20261215);boot=[]
 while len(boot)<5000:
  w=np.bincount(rng.integers(len(su),size=len(su)),minlength=len(su))[si]*np.bincount(rng.integers(len(st),size=len(st)),minlength=len(st))[ti]
  if w.sum():boot.append(metric(A[rng.integers(2,size=2)],w))
 B=np.stack(boot);G=point[:,0]-point[:,1];D=B[:,:,0]-B[:,:,1]
 def stat(x,b):return dict(mean=x.tolist(),ci95=np.quantile(b,[.025,.975],axis=0).tolist())
 res={kind:dict(conditions={m:stat(point[i,j],B[:,i,j]) for j,m in enumerate(MODES)},eeg_minus_shuffle=stat(G[i],D[:,i]),gap_vs_aligned30=stat(G[i]-G[-1],D[:,i]-D[:,-1])) for i,(kind,_,_) in enumerate(kinds)}
 with (O/'results.csv').open('x') as fp:w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write(O/'summary.json',dict(seeds=SEEDS,metrics=['BLEU1','TokenF1','Top1_fraction','MeanRank'],bootstrap='5000 crossed paired seed/subject/sentence; fixed split and donor maps; exploratory, unadjusted',results=res,scientific_validation='PENDING'))
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,ax=plt.subplots();x=np.arange(len(kinds));ci=np.quantile(D[:,:,2],[.025,.975],axis=0);ax.errorbar(x,G[:,2]*100,yerr=np.maximum(0,np.stack([G[:,2]-ci[0],ci[1]-G[:,2]])*100),fmt='o',capsize=4);ax.axhline(0,color='gray');ax.set_xticks(x,[v[0] for v in kinds]);ax.set_ylabel('Matched minus shuffled retrieval (pp)');fig.tight_layout();fig.savefig(O/'retrieval_gap.png',dpi=180);plt.close(fig)
 write(O/'COMPLETE.json',dict(execution_status='COMPLETE',runs=4 if stage=='EA5a' else 12,scientific_validation='PENDING'))
if __name__=='__main__':
 stage=sys.argv[1];cmd=sys.argv[2]
 if cmd=='run':configure(stage,sys.argv[3]);run(int(sys.argv[4]),sys.argv[5])
 elif cmd=='aggregate':aggregate_stage(stage)
 else:raise ValueError(sys.argv)
