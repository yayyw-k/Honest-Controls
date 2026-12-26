"""Y3: two additional training seeds (2026, 3407) for X3-b, using the frozen X3-b schedule unchanged.
Derived from x3b.py; only the seed list, the absence of a pilot, and a 5-seed pooled aggregate differ.
Original X3-b note follows.
X3-b: X3 rerun with a validation-only sensitivity-gated schedule (lr x input scale x epoch).
Identical to X3 except: learning-rate grid, a fixed input scale arm, and the pilot/selection rule.
Pilot generates and scores the VALIDATION split only (test rows are swapped out before any dataset is built).
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import csv, hashlib, importlib.util, json, os, random, shutil, sys
from collections import Counter
from pathlib import Path
import numpy as np
H=_paths.WORK; C=H/'stage'; V=H/'followup'
SRC=_paths.code('train_bart_final.py'); PREV=_paths.code('EA_followup_1214_gpu67.py')
SH='3099f2d2c37cb58e074158b18cb35420a06cde91459860368af4a66bc0a9ab74'
PH='eb6089cd69762d7fb212ff4aa864ebc3a82cc967fbaac3f37e0d8b18743059e9'
P=('train','val','test'); OLD_SEEDS=(42,123,312); SEEDS=(2026,3407); ALL_SEEDS=OLD_SEEDS+SEEDS; LRS=(1e-5,2e-5,5e-5); SCALES=('s1','sE'); EPOCHS=(1,2,3)
PILOT_CONDITIONS=(('natural',0,'eeg'),('aligned',.3,'eeg'),('aligned',.3,'shuffle')); GATE=0.20
CONDITIONS=(('natural',0,'eeg'),('natural',0,'shuffle'),('natural',0,'noise'),('natural',0,'zero_length'),('natural',0,'eye'),('aligned',.1,'eeg'),('aligned',.1,'shuffle'),('aligned',.3,'eeg'),('aligned',.3,'shuffle'),('unaligned',.3,'eeg'),('unaligned',.3,'shuffle'))
GIB=1024**3
X3B=_paths.WORK/'followup'/'T5_adapter_1220_X3b'
class ScaleOnly(Exception):pass

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def rawsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def get(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');t.replace(p)
def read(p):
 with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def disk(min_gib=15):
 assert shutil.disk_usage(H).free>=min_gib*GIB, f'Disk safety gate: need {min_gib} GiB free; no existing files removed'
def base(seed):
 assert sha(SRC)==SH and sha(PREV)==PH
 sp=importlib.util.spec_from_file_location('ea_previous',PREV);a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a)
 f,m,path,d,z=a.checked(seed);m.SEED=seed
 return f,m,path,d,z

def patch_source(s,out,model_path):
 edits=[
 ('from transformers import BartForConditionalGeneration, BartTokenizerFast','from transformers import T5ForConditionalGeneration as BartForConditionalGeneration, T5TokenizerFast as BartTokenizerFast'),
 ('class AuditDataset(Dataset):','gate(data, donors, em, es)\n\nclass AuditDataset(Dataset):'),
 ('eeg = normalize(r["eeg"], em, es)','eeg = inject(normalize(r["eeg"], em, es), r, self.phase, i)'),
 ('eeg = normalize(donor["eeg"], em, es)','eeg = inject(normalize(donor["eeg"], em, es), donor, self.phase, self.mapping[i])'),
 ('model = AuditModel().to(device)','model = AuditModel().to(device)\nprepare_oracle(model, tok, data, donors, em, es)'),
 ('out = ROOT / "results" / args.tag / f"{args.mode}_seed{args.seed}"',f'out = Path({str(out)!r})'),
 ('for ep in range(1, args.epochs+1):','for ep in range(1, args.epochs+1):\n    disk_guard()'),
 ]
 for old,new in edits:
  assert s.count(old)==1,('source patch mismatch',old);s=s.replace(old,new)
 assert s.count('"facebook/bart-base"')==2
 s=s.replace('"facebook/bart-base"',repr(str(model_path)))
 return s

def name(route,rho,mode,seed):return f'{route}_rho{rho:g}_{mode}_seed{seed}'

def probe_projected(Z,K,D,z,donors):
 """Exploratory COMPONENT-only ridge, not a probe of neural EEG or generator use."""
 import torch
 device='cuda:0'
 xx={};yy={};groups={}
 for p in P:
  ids=donors[p][0];off=z[p+'_offsets']
  row=np.concatenate([np.arange(*off[i:i+2]) for i in ids])
  grp=np.concatenate([np.full(off[i+1]-off[i],g) for g,i in enumerate(ids)])
  active=D[p][row,0]!=0;row=row[active];groups[p]=grp[active]
  xx[p]=torch.from_numpy(Z[p][row]).to(device,dtype=torch.float32)
  yy[p]=torch.from_numpy(K[p][row]).to(device,dtype=torch.float32)
 xm=xx['train'].mean(0);ym=yy['train'].mean(0);x=xx['train']-xm;y=yy['train']-ym
 G=x.T@x;scale=(G.diag().mean()).clamp_min(1e-8);G/=scale;cross=x.T@y/scale
 best=None;grid=[]
 for alpha in (.01,.1,1.,10.):
  R=G.clone();R.diagonal().add_(alpha);W=torch.linalg.solve(R,cross)
  loss=float((((xx['val']-xm)@W+ym-yy['val'])**2).mean());grid.append([alpha,loss])
  if best is None or loss<best[0]:best=(loss,alpha,W)
 pr=((xx['test']-xm)@best[2]+ym).cpu().numpy().astype(float);truth=yy['test'].cpu().numpy().astype(float)
 grp=groups['test'];h=[];ch=[]
 for g in np.unique(grp):
  ii=np.flatnonzero(grp==g)
  if len(ii)<=1:continue
  a=pr[ii];b=truth[ii];a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12);b/=np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12)
  v=a@b.T;tie=np.isclose(v,v.max(1)[:,None],atol=1e-7,rtol=0);h.extend((np.diag(tie)/tie.sum(1)).tolist());ch.extend([1/len(ii)]*len(ii))
 assert h
 return dict(scope='unscaled projected code alone; no natural EEG; local within-sentence recovery, not sentence generation',alphas=grid,best_alpha=best[1],test_mse=float(np.mean((pr-truth)**2)),top1=float(np.mean(h)),chance=float(np.mean(ch)),n_slots=len(h))

def pilot_dir(root,lr,scale_arm,epochs):return root/'pilot'/f'lr{lr:g}_{scale_arm}_ep{epochs}'

def worker(root,model_path,route,rho,mode,seed,lr,epochs,scale_arm,pilot=False,scale_only=False):
 import torch
 assert torch.cuda.is_available() and torch.cuda.device_count()==1
 disk();assert seed in SEEDS and lr in LRS and epochs in EPOCHS and scale_arm in SCALES
 if scale_only:assert (route,rho,mode)==('natural',0,'eeg') and not pilot
 elif pilot:raise AssertionError('Y3 has no pilot')
 else:assert (route,rho,mode) in CONDITIONS
 f,m,path,d,z=base(seed)
 if scale_only:out=root/'scales'/f'_scale_only_seed{seed}'
 elif pilot:out=pilot_dir(root,lr,scale_arm,epochs)/name(route,rho,mode,seed)
 else:out=root/'runs'/name(route,rho,mode,seed)
 assert not out.exists(),out
 out.parent.mkdir(parents=True,exist_ok=True)
 scale_file=root/'scales'/f'seed{seed}.json'
 if not scale_only:assert scale_file.is_file(),('scale must be computed before any training',seed)
 ORIG={};calls={'n':0}
 state={};route_dir=root/'designs'/f'{route}_seed{seed}';dosefile=route_dir/f'dose{rho:g}.json'
 initfile=root/'initializations'/f'seed{seed}.json'
 def gate(data,donors,em,es):
  assert np.array_equal(em,z['mu']) and np.array_equal(es,z['sd'])
  for p in P:
   ids,mp=donors[p];assert np.array_equal(ids,z[p+'_eligible']) and np.array_equal([mp[i] for i in ids],z[p+'_donors'])
  assert [len(donors[p][0]) for p in P]==[3213,574,602]
  assert len({data['test'][i]['text'] for i in donors['test'][0]})==51
  if pilot:
   # Validation-only pilot: the script's final generation/scoring block reads data['test'];
   # replace it with the validation split so no test example is ever forwarded or scored.
   ORIG['data']=data['test'];ORIG['donors']=donors['test']
   ORIG['K_val']=len({data['val'][i]['text'] for i in donors['val'][0]})
   data['test']=data['val'];donors['test']=donors['val']
 def prepare(model,tok,data,donors,em,es):
  rs=random.getstate();nr=np.random.get_state();cr=torch.get_rng_state();gr=torch.cuda.get_rng_state_all()
  if pilot:
   data=dict(data);data['test']=ORIG['data'];donors=dict(donors);donors['test']=ORIG['donors']
  try:
   wfull=model.projection.weight.detach().cpu().numpy().copy();w=wfull[:,:2520].copy()
   emb=model.bart.get_input_embeddings().weight.detach()
   assert w.shape==(768,2520) and wfull.shape==(768,2524) and emb.shape[1]==768
   init=dict(seed=seed,projection_sha256=rawsha(wfull),bias_sha256=rawsha(model.projection.bias.detach().cpu().numpy()),embedding_sha256=rawsha(emb.cpu().numpy()),base_keys_sha256=d['keys_sha256'],base_design_sha256=sha(path/'design.json'),model_snapshot=str(model_path))
   if initfile.exists():assert get(initfile)==init,('initialization mismatch',seed)
   else:write(initfile,init)
   # ---- Input scale s(seed) = RMS(T5 word embeddings) / RMS(W0 x), train eligible observed slots, before training ----
   if scale_file.exists():
    sc=get(scale_file);assert sc['initialization_sha256']==sha(initfile)
   else:
    assert scale_only,('scale file missing',seed)
    vocab=d['vocabulary'];ix={v:i for i,v in enumerate(vocab)};assert len(ix)==len(vocab)
    tids=tok([' '+v for v in vocab],add_special_tokens=False)['input_ids'];assert all(tids)
    E=np.stack([emb[ids].mean(0).float().cpu().numpy() for ids in tids]).astype(np.float64)
    Dtr=z['train_design'];off=z['train_offsets'];wt0=torch.from_numpy(w).to(emb.device,dtype=torch.float64)
    ks=ys=0.;kn=yn=0;slots=0
    for i in donors['train'][0]:
     row=data['train'][i];lo,hi=off[i:i+2];tokens=[m.word(v) for v in row['text'].split()];assert hi-lo==len(tokens)
     active=Dtr[lo:hi,0]!=0;assert np.array_equal(active,np.array([v in ix for v in tokens])&np.asarray(row['observed'],bool))
     if not active.any():continue
     kk=E[[ix[v] for v,on in zip(tokens,active) if on]]
     zz=(row['eeg']-em)/es;x=np.where(np.isfinite(zz),zz,0)[active]
     y=(torch.as_tensor(x,device=emb.device,dtype=torch.float64)@wt0.T).cpu().numpy()
     ks+=float((kk**2).sum());kn+=kk.size;ys+=float((y**2).sum());yn+=y.size;slots+=int(active.sum())
    rk=float(np.sqrt(ks/kn));ry=float(np.sqrt(ys/yn));assert rk>0 and ry>0
    sc=dict(seed=seed,s=rk/ry,rms_t5_word_embedding=rk,rms_projected_natural_eeg=ry,train_slots=slots,
            definition='s = RMS(mean-subword T5 input embeddings of train eligible observed word slots) / RMS(W0 x, natural normalized EEG of the same slots, initial projection without bias); computed before any training',
            initialization_sha256=sha(initfile),source_sha256=sha(__file__))
    write(scale_file,sc)
   state['s']=float(sc['s'])
   def hook(mod,inp,out):
    calls['n']+=1
    return out*state['s'] if scale_arm=='sE' else out
   model.projection.register_forward_hook(hook)
   if scale_only:raise ScaleOnly()
   if route=='natural':return
   wsha=rawsha(w)
   # Same unscaled component reused across doses and the paired EEG/shuffle conditions.
   dp=route_dir/'design.json'
   D={p:z[p+'_design'].astype(np.float64) for p in P}
   if dp.exists():
    q=get(dp);assert q['projection_sha256']==wsha and q['initialization']==init and q['source_sha256']==sha(__file__)
    for p in P:
     fp=route_dir/f'{p}_component.npy';assert sha(fp)==q['component_sha256'][p];state[p]=np.load(fp,mmap_mode='r')
   else:
    assert not route_dir.exists(),('partial design preserved',str(route_dir))
    disk(17);route_dir.mkdir(parents=True)
    vocab=d['vocabulary'];ix={v:i for i,v in enumerate(vocab)};assert len(ix)==len(vocab)
    # T5's own SentencePiece tokenization, no special tokens; one averaged key per original word slot.
    tids=tok([' '+v for v in vocab],add_special_tokens=False)['input_ids'];assert all(tids)
    E=np.stack([emb[ids].mean(0).cpu().numpy() for ids in tids]).astype(np.float64);assert E.shape==(len(vocab),768) and np.isfinite(E).all()
    np.save(route_dir/'vocab_embeddings.npy',E)
    K={}
    for p in P:
     k=np.zeros((len(D[p]),768),dtype=np.float64);off=z[p+'_offsets']
     for i,row in enumerate(data[p]):
      lo,hi=off[i:i+2];tokens=[m.word(v) for v in row['text'].split()];assert hi-lo==len(tokens)
      active=D[p][lo:hi,0]!=0;assert np.array_equal(active,np.array([v in ix for v in tokens])&np.asarray(row['observed'],bool))
      k[lo:hi][active]=E[[ix[v] for v,on in zip(tokens,active) if on]]
     K[p]=k
    ii=np.concatenate([np.arange(*z['train_offsets'][i:i+2]) for i in donors['train'][0]])
    idx=ii[D['train'][ii,0]!=0];B=np.linalg.lstsq(D['train'][idx],K['train'][idx],rcond=1e-10)[0]
    for p in P:
     active=D[p][:,0]!=0;K[p][active]-=D[p][active]@B
    dev=emb.device;wt=torch.from_numpy(w).to(dev,dtype=torch.float64)
    if route=='aligned':Q=torch.linalg.solve(wt@wt.T,wt).cpu().numpy()
    else:
     rg=np.random.default_rng(20261215);Q=np.linalg.qr(rg.standard_normal((2520,768)),mode='reduced')[0].T.copy();assert np.allclose(Q@Q.T,np.eye(768),atol=1e-10)
    err=float(np.linalg.norm(Q@w.T-np.eye(768))/np.sqrt(768));assert route!='aligned' or err<1e-6
    finite=np.concatenate([np.isfinite(data['train'][i]['eeg']) for i in donors['train'][0]]);finite &= (D['train'][ii,0]!=0)[:,None]
    _,inv=np.unique(np.packbits(finite,axis=0).T.copy(),axis=0,return_inverse=True);inv=inv.reshape(-1);W=np.zeros((13,2520),np.float64)
    for g in np.unique(inv):
     cols=np.flatnonzero(inv==g);ok=finite[:,cols[0]];assert ok.any();W[:,cols]=np.linalg.lstsq(D['train'][ii][ok],K['train'][ii][ok],rcond=1e-10)[0]@Q[:,cols]
    del finite
    np.savez_compressed(route_dir/'alignment_parameters.npz',Q=Q,W=W,B=B,projection=w)
    qt=torch.as_tensor(Q,dtype=torch.float64,device=dev);ww=torch.as_tensor(W,dtype=torch.float64,device=dev)
    alignment={};hashes={};Z={}
    for p in P:
     ff=np.concatenate([np.isfinite(row['eeg']) for row in data[p]])
     fp=route_dir/f'{p}_component.npy';arr=np.lib.format.open_memmap(fp,mode='w+',dtype='float32',shape=(len(D[p]),2520));dot=kk=yy=0.
     proj=np.empty((len(D[p]),768),dtype=np.float32)
     for lo in range(0,len(D[p]),512):
      hi=min(lo+512,len(D[p]));k=torch.as_tensor(K[p][lo:hi],device=dev);dv=torch.as_tensor(D[p][lo:hi],device=dev);j=(k@qt-dv@ww)*torch.as_tensor(ff[lo:hi],device=dev);stored=j.float();arr[lo:hi]=stored.cpu().numpy()
      y=stored.double()@wt.T;dot+=float((y*k).sum());kk+=float(k.square().sum());yy+=float(y.square().sum());proj[lo:hi]=y.float().cpu().numpy()
     arr.flush();del arr,ff;state[p]=np.load(fp,mmap_mode='r');hashes[p]=sha(fp);Z[p]=proj
     alignment[p]=dict(projection_cosine=dot/max(np.sqrt(kk*yy),1e-20),relative_l2_error=float(np.sqrt(max(0,kk+yy-2*dot)/max(kk,1e-20))),projected_to_key_rms_ratio=float(np.sqrt(yy/max(kk,1e-20))))
    write(route_dir/'alignment_diagnostic.json',alignment)
    assert all(v['projection_cosine']>=.90 for v in alignment.values()) if route=='aligned' else all(abs(v['projection_cosine'])<.1 for v in alignment.values()),('alignment gate',route,alignment)
    probe=probe_projected(Z,K,D,z,donors);del Z,K
    q=dict(route=route,seed=seed,initialization=init,projection_sha256=wsha,source_sha256=sha(__file__),component_sha256=hashes,alignment=alignment,unmasked_inverse_error=err,embedding='Frozen initial Flan-T5-base shared input embedding, mean native subword embeddings; original vocab and slot mask',token_ids=tids,vocabulary=vocab,coverage=d['coverage'],alignment_parameters_sha256=sha(route_dir/'alignment_parameters.npz'),vocab_embeddings_sha256=sha(route_dir/'vocab_embeddings.npy'),component_only_ridge=probe)
    write(dp,q)
   def moments(p,ids,amp=None):
    sx=np.zeros(2520);sj=sx.copy();xx=sx.copy();jj=sx.copy();xj=sx.copy();cross=np.zeros((13,2520));dn=jn=0.;n=0;off=z[p+'_offsets']
    for i in ids:
     lo,hi=off[i:i+2];raw=data[p][i]['eeg'];zz=(raw-em)/es;x=np.where(np.isfinite(zz),zz,0).astype(np.float32).astype(np.float64)
     j=np.asarray(state[p][lo:hi],dtype=np.float64)
     if amp is not None:j=(x+amp*j).astype(np.float32).astype(np.float64)-x
     sx+=x.sum(0);sj+=j.sum(0);xx+=(x*x).sum(0);jj+=(j*j).sum(0);xj+=(x*j).sum(0);n+=len(x);dv=D[p][lo:hi];cross+=dv.T@j;dn+=float((dv*dv).sum());jn+=float((j*j).sum())
    vx=float(np.mean(xx/n-(sx/n)**2));vj=float(np.mean(jj/n-(sj/n)**2));cv=float(np.mean(xj/n-sx*sj/n**2));assert vx>0 and vj>0
    return dict(base_variance=vx,component_variance=vj,covariance=cv,component_ratio=vj/(vx+vj),combined_variance_ratio=vj/(vx+vj+2*cv),nuisance_cross_norm=float(np.linalg.norm(cross)/max(np.sqrt(dn*jn),1e-20)))
   if dosefile.exists():
    dose=get(dosefile);assert dose['design_sha256']==sha(dp) and dose['rho']==rho
   else:
    b=moments('train',donors['train'][0]);amp=float(np.sqrt(rho/(1-rho)*b['base_variance']/b['component_variance']))
    di={p:{mo:moments(p,ids if mo=='eeg' else [mp[i] for i in ids],amp) for mo in ('eeg','shuffle')} for p,(ids,mp) in donors.items()}
    tr=di['train']['eeg'];assert abs(tr['component_ratio']-rho)<.001 and tr['nuisance_cross_norm']<1e-6,('dose gate',tr)
    dose=dict(rho=rho,amplitude=amp,design_sha256=sha(dp),diagnostics=di,scaled_projected_to_key_rms_ratio={p:amp*q['alignment'][p]['projected_to_key_rms_ratio'] for p in P});write(dosefile,dose)
   state['amp']=dose['amplitude']
  finally:
   random.setstate(rs);np.random.set_state(nr);torch.set_rng_state(cr);torch.cuda.set_rng_state_all(gr)
 def inject(eeg,row,p,i):
  if route=='natural':return eeg
  if pilot and p=='test':p='val'
  lo,hi=z[p+'_offsets'][i:i+2];j=state[p][lo:hi];assert j.shape==eeg.shape
  return (eeg+state['amp']*j.astype(np.float64)).astype(np.float32)
 s=patch_source(SRC.read_text(),out,model_path)
 sys.argv=[str(SRC),'--mode',mode,'--seed',str(seed),'--epochs',str(epochs),'--batch-size','16','--lr',str(lr),'--tag','X3b']
 ns={'__file__':str(SRC),'__name__':'__main__','gate':gate,'inject':inject,'prepare_oracle':prepare,'disk_guard':disk}
 try:exec(compile(s,str(SRC),'exec'),ns)
 except ScaleOnly:
  assert scale_only;(out/'COMPLETE').parent.mkdir(parents=True,exist_ok=True);(out/'COMPLETE').write_text('SCALE_ONLY\n');return
 assert not scale_only,'scale-only run did not stop after scale computation'
 assert calls['n']>0,'projection forward hook never fired: input scale would not be applied'
 if pilot:
  # Everything the script wrote is VALIDATION output (test was swapped out before dataset construction).
  (out/'predictions.csv').rename(out/'val_predictions.csv');(out/'metrics.json').rename(out/'val_metrics.json')
  met=get(out/'val_metrics.json');assert len(met['history'])==epochs and met['retrieval_candidates']==ORIG['K_val'] and met['test_samples']==574
  rows=read(out/'val_predictions.csv')
  write(out/'run_report.json',dict(seed=seed,route=route,rho=rho,mode=mode,lr=lr,epochs=epochs,scale_arm=scale_arm,scale_value=state['s'],split='val',
   val_loss=met['history'][-1]['val_loss'],val_top1=met['retrieval_top1'],val_bleu1=met['bleu1'],K_val=met['retrieval_candidates'],
   unique_predictions=len({r['prediction'] for r in rows}),projection_hook_calls=calls['n'],source_sha256=sha(__file__),initialization_sha256=sha(initfile),
   scale_sha256=sha(scale_file),test_forwarded=False))
 else:
  rows=read(out/'predictions.csv');ref=read(f.dest(seed,'0','eeg')/'predictions.csv')
  assert len(rows)==len(ref)==602 and [(r['subject'],r['reference']) for r in rows]==[(r['subject'],r['reference']) for r in ref]
  met=get(out/'metrics.json');assert met['retrieval_candidates']==51 and not met['teacher_forcing_eval'] and len(met['history'])==epochs
  report=dict(seed=seed,route=route,rho=rho,mode=mode,lr=lr,epochs=epochs,scale_arm=scale_arm,scale_value=state['s'],scale_sha256=sha(scale_file),projection_hook_calls=calls['n'],source_sha256=sha(__file__),prediction_sha256=sha(out/'predictions.csv'),metrics_sha256=sha(out/'metrics.json'),initialization_sha256=sha(initfile),base_design_sha256=sha(path/'design.json'),unique_predictions=len({r['prediction'] for r in rows}))
  if route!='natural':
   di=get(dosefile);report.update(dose_sha256=sha(dosefile),actual_train_rho=di['diagnostics']['train'][mode]['component_ratio'],actual_test_rho=di['diagnostics']['test'][mode]['component_ratio'])
  else:
   report.update(actual_train_rho=0.,actual_test_rho=0.)
  write(out/'run_report.json',report)
 (out/'COMPLETE').write_text('PASS\n')

def aggregate(root):
 schedule=get(root/'schedule.json');lr=schedule['lr'];ep=schedule['epochs'];sa=schedule['scale_arm']
 keys=None;A=[];rows=[]
 def f1(h,r):return 2*sum((h&r).values())/max(1,sum(h.values())+sum(r.values()))
 for seed in ALL_SEEDS:
  sroot=X3B if seed in OLD_SEEDS else root
  vs=[]
  for route,rho,mode in CONDITIONS:
   p=sroot/'runs'/name(route,rho,mode,seed);assert (p/'COMPLETE').is_file()
   rr=get(p/'run_report.json');met=get(p/'metrics.json');assert (rr['route'],rr['rho'],rr['mode'],rr['seed'],rr['lr'],rr['epochs'],rr['scale_arm'])==(route,rho,mode,seed,lr,ep,sa)
   assert rr['prediction_sha256']==sha(p/'predictions.csv') and rr['metrics_sha256']==sha(p/'metrics.json') and rr['initialization_sha256']==sha(sroot/'initializations'/f'seed{seed}.json')
   if route!='natural':assert rr['dose_sha256']==sha(sroot/'designs'/f'{route}_seed{seed}'/f'dose{rho:g}.json')
   ls=sorted(read(p/'predictions.csv'),key=lambda r:(r['subject'],r['reference']));kk=[(r['subject'],r['reference']) for r in ls];assert len(kk)==len(set(kk))==602
   if keys is None:keys=kk;refs=sorted(set(r for _,r in kk));assert len(refs)==51;cand=[Counter(r.lower().split()) for r in refs]
   assert kk==keys;aa=[]
   for r in ls:
    h=Counter(r['prediction'].lower().split());q=Counter(r['reference'].lower().split());sc=np.array([f1(h,c) for c in cand]);v=sc[refs.index(r['reference'])];ties=(sc==v).sum();gt=(sc>v).sum()
    aa.append([sum((h&q).values()),sum(h.values()),sum(q.values()),f1(h,q),float(gt==0)/ties,1+gt+(ties-1)/2])
   x=np.array(aa);z=x.sum(0);bl=100*z[0]/max(1,z[1])*min(1,np.exp(1-z[2]/max(1,z[1])));assert np.allclose([bl,*x[:,3:].mean(0)],[met[v] for v in ('bleu1','token_f1','retrieval_top1','retrieval_mean_rank')],atol=1e-10)
   rows.append(dict(seed=seed,route=route,rho=rho,mode=mode,lr=lr,epochs=ep,scale_arm=sa,scale_value=rr['scale_value'],bleu1=met['bleu1'],token_f1=met['token_f1'],retrieval_top1=met['retrieval_top1'],mean_rank=met['retrieval_mean_rank'],val_loss=met['history'][-1]['val_loss'],unique_predictions=rr['unique_predictions'],actual_train_rho=rr['actual_train_rho'],actual_test_rho=rr['actual_test_rho'],prediction_sha256=rr['prediction_sha256']));vs.append(x)
  A.append(vs)
 A=np.array(A);NS=len(ALL_SEEDS);assert A.shape==(NS,11,602,6)
 su,si=np.unique([k[0] for k in keys],return_inverse=True);st,ti=np.unique([k[1] for k in keys],return_inverse=True)
 def metric(a,w):
  z=(a*w[None,None,:,None]).sum(2);b=100*z[...,0]/np.maximum(1,z[...,1])*np.minimum(1,np.exp(1-z[...,2]/np.maximum(1,z[...,1])));return np.concatenate([b[...,None],z[...,3:]/w.sum()],axis=-1).mean(0)
 point=metric(A,np.ones(len(keys)));rng=np.random.default_rng(20261215);boot=[]
 while len(boot)<5000:
  w=np.bincount(rng.integers(len(su),size=len(su)),minlength=len(su))[si]*np.bincount(rng.integers(len(st),size=len(st)),minlength=len(st))[ti]
  if w.sum():boot.append(metric(A[rng.integers(NS,size=NS)],w))
 B=np.stack(boot);seedvals=np.stack([metric(A[i:i+1],np.ones(len(keys))) for i in range(NS)])
 labels=[f'{r}_rho{rho:g}_{m}' for r,rho,m in CONDITIONS]
 def stat(x,b):return dict(mean=x.tolist(),ci95=np.quantile(b,[.025,.975],axis=0).tolist())
 weights={'natural_EEG_minus_shuffle':{0:1,1:-1},'natural_EEG_minus_noise':{0:1,2:-1},'natural_EEG_minus_length':{0:1,3:-1},'natural_EEG_minus_ET':{0:1,4:-1},'aligned10_gap':{5:1,6:-1},'aligned30_gap':{7:1,8:-1},'unaligned30_gap':{9:1,10:-1},'D_route_30':{7:1,8:-1,9:-1,10:1},'aligned10_increment_from_natural_gap':{5:1,6:-1,0:-1,1:1},'aligned30_increment_from_natural_gap':{7:1,8:-1,0:-1,1:1},'unaligned30_increment_from_natural_gap':{9:1,10:-1,0:-1,1:1}}
 cons={};crows=[];names=['BLEU1','TokenF1','Top1_fraction','MeanRank']
 for label,ww in weights.items():
  x=sum(v*point[i] for i,v in ww.items());b=sum(v*B[:,i] for i,v in ww.items());sv=sum(v*seedvals[:,i] for i,v in ww.items())
  ss=stat(x,b);ss['seed_values']={str(s):sv[j].tolist() for j,s in enumerate(ALL_SEEDS)};cons[label]=ss
  for j,metricname in enumerate(names):
   crows.append(dict(contrast=label,metric=metricname,mean=float(x[j]),ci_low=ss['ci95'][0][j],ci_high=ss['ci95'][1][j],**{f'seed{s}':float(sv[k,j]) for k,s in enumerate(ALL_SEEDS)}))
 for fn,ls in [('results.csv',rows),('contrasts.csv',crows)]:
  with (root/fn).open('x',newline='') as fp:w=csv.DictWriter(fp,fieldnames=list(ls[0]));w.writeheader();w.writerows(ls)
 diagnostics={}
 for seed in ALL_SEEDS:
  sroot=X3B if seed in OLD_SEEDS else root
  for route in ('aligned','unaligned'):
   q=get(sroot/'designs'/f'{route}_seed{seed}'/'design.json');sv=get(sroot/'scales'/f'seed{seed}.json');applied=sv['s'] if sa=='sE' else 1.
   inj={}
   for rho in ((.1,.3) if route=='aligned' else (.3,)):
    do=get(sroot/'designs'/f'{route}_seed{seed}'/f'dose{rho:g}.json');inj[f'{rho:g}']={p:applied*v for p,v in do['scaled_projected_to_key_rms_ratio'].items()}
   diagnostics[f'{route}_seed{seed}']=dict(alignment=q['alignment'],component_only_ridge=q['component_only_ridge'],scale=sv,applied_scale=applied,
     injected_to_key_rms_ratio_after_scale=inj,note='key = nuisance-residualized T5 mean-subword embedding; ratio approximates injected size relative to native embedding scale')
 write(root/'summary.json',dict(seeds=ALL_SEEDS,new_seeds=SEEDS,reused_seeds_from_X3b=OLD_SEEDS,schedule=schedule,runs_new=22,runs_reused=33,metrics=names,conditions={k:stat(point[i],B[:,i]) for i,k in enumerate(labels)},contrasts=cons,route_diagnostics=diagnostics,bootstrap='5000 crossed paired seed (5)/subject/sentence resamples, conditional on reused split and seed-specific donor maps; exploratory, no multiplicity correction; post hoc robustness (Y3)',scientific_validation='PENDING'))
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(7,4));labels2=['aligned10_gap','aligned30_gap','unaligned30_gap','D_route_30'];mean=np.array([cons[n]['mean'][2] for n in labels2])*100;ci=np.array([cons[n]['ci95'] for n in labels2])[:,:,2]*100;ax.errorbar(range(4),mean,yerr=np.maximum(0,np.stack([mean-ci[:,0],ci[:,1]-mean])),fmt='o',capsize=4);ax.axhline(0,color='gray');ax.set_xticks(range(4),['Aligned 10%','Aligned 30%','Unaligned 30%','Direct route difference'],rotation=15);ax.set_ylabel('Matched minus shuffled retrieval (pp), 5 seeds');fig.tight_layout();fig.savefig(root/'route_contrast.png',dpi=180);plt.close(fig)
 write(root/'COMPLETE.json',dict(execution_status='COMPLETE',runs_new=22,runs_reused=33,seeds=ALL_SEEDS,scientific_validation='PENDING'))

if __name__=='__main__':
 action=sys.argv[1];root=Path(sys.argv[2])
 if action=='aggregate':aggregate(root)
 elif action=='worker':
  _,_,_,model,route,rho,mode,seed,lr,ep,scale_arm,pilot,scale_only=sys.argv
  worker(root,Path(model),route,float(rho),mode,int(seed),float(lr),int(ep),scale_arm,bool(int(pilot)),bool(int(scale_only)))
 else:raise ValueError(action)
