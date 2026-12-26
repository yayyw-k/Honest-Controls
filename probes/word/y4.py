"""Y4 (X4-NL, v3): nonlinear-only oracle codes for the word probe. Post hoc, optional.
Same R9-word data seed 42, split, slots, donor map and 13-column nuisance design as X4.
Target BART768 only. Code injected into normalized EEG (2520 dims) BEFORE probe nuisance regression.
Codes (pre-fixed order, v3): S = eps * standardize(A k) with eps in {+1,-1} drawn independently per slot (seed 20261221, slot-index based);
Q = standardize((A k)^2); F1,F2,F3,F5 = standardize(cos(B k + b)), sigma in (1,2,3,5).
k = BART768 vocabulary embedding standardized with train-slot statistics. RNG seed 20261220 (fresh per code).
Selection gate (validation only; natural EEG + nominal rho 3%, pre-nuisance, MLP seed 42):
  ridge val top-1 <= chance + 5pp AND MLP val top-1 >= 80%; first passing code in order; none -> stop.
Main: selected code x rho {0.3,1,3}% x {EEG+code, shuffle+code} x {ridge, MLP} x MLP seeds (42,123,312) x nuisance {raw, residualized}.
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import csv, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import r9word_original as r
P=r.P;V=r.V;O=V/'X4_NL_1220'
SEEDS=(42,123,312);GATE_SEED=42
GRID=((.001,0),(.001,.0001),(.0003,0),(.0003,.0001))
BATCH=256;MAX_EPOCHS=100;PATIENCE=8;DEVICE='cuda:0'
CODE_SEED=20261220;EPS_SEED=20261221;CODES=(('S','sign'),('Q',None),('F1',1.),('F2',2.),('F3',3.),('F5',5.))
GATE_RHO=.03;RHOS=(.003,.01,.03);DIAG_RHO=.1
GATE_RIDGE_MARGIN=.05;GATE_MLP_MIN=.80
BOOT_SEED=20261215;SEED_BOOT=20261217
write=r.write

# ---------- probes (math identical to R9-word ridge and X4 MLP; also return validation predictions) ----------
def ridge(X,Y):
 d=r.DVC
 tr=torch.as_tensor(X['train'],device=d,dtype=torch.float64);y=torch.as_tensor(Y['train'],device=d,dtype=torch.float64)
 mu=tr.mean(0);sd=tr.std(0,unbiased=False).clamp_min(1e-8);tr=(tr-mu)/sd;ym=y.mean(0);y=y-ym
 G=tr.T@tr;scale=G.diag().sum().clamp_min(1e-8)/len(tr);G/=scale;cross=tr.T@y/scale
 vx=(torch.as_tensor(X['val'],device=d,dtype=torch.float64)-mu)/sd;vy=torch.as_tensor(Y['val'],device=d,dtype=torch.float64);best=None;grid=[]
 for a in r.A:
  g=G.clone();g.diagonal().add_(a);w=torch.linalg.solve(g,cross);loss=float(((vx@w+ym-vy)**2).mean());grid.append([a,loss]);del g
  if best is None or loss<best[0]:best=(loss,a,w)
 tx=(torch.as_tensor(X['test'],device=d,dtype=torch.float64)-mu)/sd
 out={'val':(vx@best[2]+ym).cpu().numpy(),'test':(tx@best[2]+ym).cpu().numpy()}
 del tr,G,cross,vx,tx;torch.cuda.empty_cache()
 return out,dict(alpha=best[1],val_loss=best[0],grid=grid)
def mlp(X,Y,seed):
 torch.backends.cuda.matmul.allow_tf32=False
 tr=torch.as_tensor(X['train'],device=DEVICE,dtype=torch.float32);ty=torch.as_tensor(Y['train'],device=DEVICE,dtype=torch.float32)
 mu=tr.mean(0);sd=tr.std(0,unbiased=False).clamp_min(1e-8);tr=(tr-mu)/sd
 va=(torch.as_tensor(X['val'],device=DEVICE,dtype=torch.float32)-mu)/sd;vy=torch.as_tensor(Y['val'],device=DEVICE,dtype=torch.float32)
 best=None;grid=[]
 for lr,wd in GRID:
  torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
  model=nn.Sequential(nn.Linear(tr.shape[1],512),nn.GELU(),nn.Dropout(.1),nn.Linear(512,ty.shape[1])).to(DEVICE)
  opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd);local=None;stale=0
  rg=torch.Generator(device=DEVICE).manual_seed(seed);hist=[]
  for epoch in range(1,MAX_EPOCHS+1):
   model.train()
   for idx in torch.randperm(len(tr),generator=rg,device=DEVICE).split(BATCH):
    opt.zero_grad(set_to_none=True);loss=(model(tr[idx])-ty[idx]).square().mean();loss.backward();opt.step()
   model.eval()
   with torch.no_grad():loss=float((model(va)-vy).square().mean())
   assert np.isfinite(loss);hist.append(loss)
   if local is None or loss<local[0]:local=(loss,epoch,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()});stale=0
   else:stale+=1
   if stale>=PATIENCE:break
  grid.append(dict(lr=lr,wd=wd,best_epoch=local[1],val_loss=local[0],history=hist))
  if best is None or local[0]<best[0]:best=(*local,lr,wd)
 model.load_state_dict(best[2]);model.eval()
 with torch.no_grad():
  out={'val':model(va).cpu().numpy().astype(float),'test':model((torch.as_tensor(X['test'],device=DEVICE,dtype=torch.float32)-mu)/sd).cpu().numpy().astype(float)}
 del tr,ty,va,vy,model;torch.cuda.empty_cache()
 return out,dict(lr=best[3],wd=best[4],best_epoch=best[1],val_loss=best[0],grid=grid)
def top1(pred,truth,grp):
 h,v,n=r.within(pred,truth,grp);return h,v,n,float(h[v].mean()),float(np.mean(1/n[grp[v]]))
def transform(X,D,resid):
 if not resid:return X
 beta=np.linalg.lstsq(D['train'],X['train'],rcond=1e-10)[0];return {p:X[p]-D[p]@beta for p in P}

# ---------- codes ----------
def code_table(name,sigma,K,counts):
 """K: standardized vocab keys (|V|,768). Returns train-slot-standardized code table (|V|,2520) and its RNG hash.
 For S the table is standardize(A k); the per-slot sign is applied in components()."""
 rng=np.random.default_rng(CODE_SEED)
 if sigma=='sign':
  A=rng.normal(0,np.sqrt(1/768),size=(2520,768));raw=K@A.T;h=hashlib.sha256(A.tobytes()).hexdigest()
 elif sigma is None:
  A=rng.normal(0,np.sqrt(1/768),size=(2520,768));raw=(K@A.T)**2;h=hashlib.sha256(A.tobytes()).hexdigest()
 else:
  B=rng.normal(0,sigma/np.sqrt(768),size=(2520,768));b=rng.uniform(0,2*np.pi,size=2520);raw=np.cos(K@B.T+b)
  h=hashlib.sha256(B.tobytes()+b.tobytes()).hexdigest()
 w=counts/counts.sum();mu=w@raw;sd=np.sqrt(w@(raw-mu)**2);assert (sd>0).all()
 return (raw-mu)/sd,h

class Mom:
 """Original EA definition: per-dimension variances over all slots of eligible trials, averaged over dims; component scales with amplitude."""
 def __init__(s):s.n=0;s.sx=np.zeros(2520);s.xx=np.zeros(2520);s.sj=np.zeros(2520);s.jj=np.zeros(2520);s.xj=np.zeros(2520)
 def add(s,x,j):x=x.astype(np.float64);j=j.astype(np.float64);s.n+=len(x);s.sx+=x.sum(0);s.xx+=(x*x).sum(0);s.sj+=j.sum(0);s.jj+=(j*j).sum(0);s.xj+=(x*j).sum(0)
 def stats(s,a=1.):
  n=s.n;vx=float(np.mean(s.xx/n-(s.sx/n)**2));vj=a*a*float(np.mean(s.jj/n-(s.sj/n)**2));cv=a*float(np.mean(s.xj/n-s.sx*s.sj/n**2))
  return dict(n_slots=n,base_variance=vx,component_variance=vj,covariance=cv,component_ratio=vj/(vx+vj),combined_variance_ratio=vj/(vx+vj+2*cv))
 def amp(s,rho):st=s.stats();return float(np.sqrt(rho/(1-rho)*st['base_variance']/st['component_variance']))

def prepare():
 assert r.sha(r.S)=='3099f2d2c37cb58e074158b18cb35420a06cde91459860368af4a66bc0a9ab74'
 prev=_paths.code('EA_followup_1214_gpu67.py');assert r.sha(prev)=='eb6089cd69762d7fb212ff4aa864ebc3a82cc967fbaac3f37e0d8b18743059e9'
 spec=importlib.util.spec_from_file_location('ea',prev);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);f,m,path,d,z=a.checked(42)
 data,donors=m.load_data();mu,sd,norm=m.exact_normalizer(data);assert np.array_equal(mu,z['mu']) and np.array_equal(sd,z['sd'])
 vocab=d['vocabulary'];ix={w:i for i,w in enumerate(vocab)}
 ep=r.E4/'designs/seed42';ed=r.read(ep/'design.json')
 assert ed['vocabulary']==vocab and ed['base_keys_sha256']==d['keys_sha256'] and ed['base_design_sha256']==r.sha(path/'design.json')
 assert r.sha(ep/'vocab_embeddings.npy')==ed['vocab_embeddings_sha256']
 E=np.load(ep/'vocab_embeddings.npy',allow_pickle=False).astype(float);assert E.shape==(len(vocab),768)
 X={k:{} for k in ('eeg','shuffle')};C={k:{} for k in ('rec','don')};D={};L={};G={};T={};Ssub={};LD={};RI={};DI={}
 for p in P:
  ids,mp=donors[p];assert np.array_equal(ids,z[p+'_eligible']) and np.array_equal([mp[i] for i in ids],z[p+'_donors'])
  xs={k:[] for k in X};ls=[];dl=[];df=[];rf=[];ds=[];gs=[];text=[];sub=[];ri=[];di=[]
  for q,i in enumerate(ids):
   rr=data[p][i];jj=mp[i];don=data[p][jj];lo,hi=z[p+'_offsets'][i:i+2];dlo,dhi=z[p+'_offsets'][jj:jj+2]
   de=z[p+'_design'][lo:hi];ok=de[:,0]!=0;tokens=[m.word(t) for t in rr['text'].split()];assert len(tokens)==rr['length']==hi-lo==dhi-dlo
   assert np.array_equal(ok,np.asarray(rr['observed'],bool)&np.array([t in ix for t in tokens]))
   dok=z[p+'_design'][dlo:dhi][:,0]!=0;dtok=[m.word(t) for t in don['text'].split()]
   assert np.array_equal(dok,np.asarray(don['observed'],bool)&np.array([t in ix for t in dtok]))
   eg=norm(rr['eeg'],mu,sd);sh=norm(don['eeg'],mu,sd);assert np.isfinite(eg).all() and np.isfinite(sh).all()
   xs['eeg'].append(eg[ok].astype(np.float32));xs['shuffle'].append(sh[ok].astype(np.float32))
   ls.extend(ix[t] for t,on in zip(tokens,ok) if on)
   # donor label at the recipient's selected positions (-1 where the donor slot carries no code)
   dl.extend(ix[dtok[t]] if dok[t] else -1 for t in np.flatnonzero(ok))
   rf.append(np.isfinite(rr['eeg'])[ok]);df.append(np.isfinite(don['eeg'])[ok]);sel=np.flatnonzero(ok);ri.extend(lo+sel);di.extend(dlo+sel)
   ds.append(de[ok]);gs.extend([q]*int(ok.sum()));text.append(rr['text']);sub.append(rr['subject'])
  for k in X:X[k][p]=np.concatenate(xs[k])
  L[p]=np.array(ls);LD[p]=np.array(dl);RI[p]=np.array(ri);DI[p]=np.array(di);C['rec'][p]=np.concatenate(rf);C['don'][p]=np.concatenate(df)
  D[p]=np.concatenate(ds).astype(float);G[p]=np.array(gs);T[p]=text;Ssub[p]=sub;print('PREPARED',p,len(L[p]),flush=True)
 assert [len(T[p]) for p in P]==[3213,574,602] and len(L['test'])==3650 and len(set(T['test']))==51
 original=np.load(V/'EA_followup_1214/EA1/rho0.003_eeg_seed42/word_probe.npz',allow_pickle=False)
 assert np.array_equal(G['test'],original['query_index']) and np.array_equal(np.array(Ssub['test'])[G['test']],original['subject']) and np.array_equal(np.array(T['test'])[G['test']],original['reference'])
 # eps for S: one value per slot of the split's slot table (z offsets), drawn train, val, test in order; fixed for all seeds
 er=np.random.default_rng(EPS_SEED);EPS={p:er.choice(np.array([-1.,1.]),size=len(z[p+'_design'])) for p in P}
 for p in P:assert RI[p].max()<len(EPS[p]) and DI[p].max()<len(EPS[p])
 counts=np.bincount(L['train'],minlength=len(vocab)).astype(float)
 km=counts/counts.sum()@E;ks=np.sqrt(counts/counts.sum()@(E-km)**2);K=(E-km)/np.maximum(ks,1e-12)
 # Base moments over ALL slots of eligible train trials (EA definition); component is zero outside selected slots.
 base={'eeg':Mom(),'shuffle':Mom()}
 ids,mp=donors['train']
 for i in ids:
  rr=data['train'][i];don=data['train'][mp[i]];lo,hi=z['train_offsets'][i:i+2]
  z0=np.zeros((hi-lo,2520));base['eeg'].add(norm(rr['eeg'],mu,sd),z0);base['shuffle'].add(norm(don['eeg'],mu,sd),z0)
 return dict(X=X,C=C,D=D,L=L,LD=LD,RI=RI,DI=DI,EPS=EPS,G=G,T=T,S=Ssub,E=E,K=K,counts=counts,vocab=vocab,base=base,data=data,donors=donors,z=z,norm=norm,mu=mu,sd=sd,d=d,ed=ed)

def components(S,table,signed=False):
 """Code at the selected slots, masked by the raw-EEG finite mask of the row that carries it (EA convention).
 signed: multiply by eps of the slot that carries the code (recipient slot for EEG+code, donor slot for shuffle+code)."""
 rec={};don={}
 for p in P:
  er=S['EPS'][p][S['RI'][p]][:,None] if signed else 1.;ed_=S['EPS'][p][S['DI'][p]][:,None] if signed else 1.
  rec[p]=(table[S['L'][p]]*S['C']['rec'][p]*er).astype(np.float32)
  lab=S['LD'][p];c=np.zeros((len(lab),2520),np.float32);on=lab>=0;c[on]=table[lab[on]];don[p]=(c*S['C']['don'][p]*ed_).astype(np.float32)
 return rec,don
def dose(S,rec,don):
 """Train amplitude per rho from the natural-EEG full-eligible-trial ratio; same amplitude for shuffle+code."""
 mr={'eeg':Mom(),'shuffle':Mom()}
 # selected-slot component contributions; non-selected slots add base only (already in S['base'])
 for k,comp,x in (('eeg',rec['train'],S['X']['eeg']['train']),('shuffle',don['train'],S['X']['shuffle']['train'])):
  b=S['base'][k];m=mr[k];m.n=b.n;m.sx=b.sx;m.xx=b.xx
  m.sj=comp.astype(np.float64).sum(0);m.jj=np.einsum('ij,ij->j',comp.astype(np.float64),comp.astype(np.float64))
  xx=S['X'][k]['train'].astype(np.float64);m.xj=np.einsum('ij,ij->j',xx,comp.astype(np.float64));del xx
 amps={rho:mr['eeg'].amp(rho) for rho in sorted(set(RHOS)|{GATE_RHO,DIAG_RHO})}
 diag={str(rho):{k:mr[k].stats(a) for k in mr} for rho,a in amps.items()}
 for rho,a in amps.items():assert abs(diag[str(rho)]['eeg']['component_ratio']-rho)<5e-5,(rho,diag[str(rho)])
 return amps,diag

def boot_weights(S):
 su,si=np.unique(S['S']['test'],return_inverse=True);st,ti=np.unique(S['T']['test'],return_inverse=True);rng=np.random.default_rng(BOOT_SEED);ws=[np.ones(602)]
 while len(ws)<5001:
  w=np.bincount(rng.integers(len(su),size=len(su)),minlength=len(su))[si]*np.bincount(rng.integers(len(st),size=len(st)),minlength=len(st))[ti]
  if w.sum():ws.append(w)
 return np.asarray(ws,float)

def main():
 assert not O.exists(),O
 O.mkdir(parents=True)
 S=prepare();E=S['E'];gr=S['G']
 Yraw={p:E[S['L'][p]] for p in P};Yres=transform(Yraw,S['D'],True)
 design=dict(experiment='Y4 (X4-NL)',post_hoc=True,target='BART768',data_seed=42,mlp_seeds=SEEDS,gate_seed=GATE_SEED,codes=[c[0] for c in CODES],code_seed=CODE_SEED,
  code_definitions={'S':'eps * standardize(A k), A_ij ~ N(0,1/768) (seed 20261220); eps=+-1 per slot of the split slot table, default_rng(20261221) drawn train,val,test; the code and its eps belong to the EEG row that carries it; fixed across MLP seeds','Q':'standardize((A k)^2), A_ij ~ N(0,1/768)','F_sigma':'standardize(cos(B k + b)), B_ij ~ N(0, sigma^2/768), b ~ U[0,2pi]; fresh default_rng(20261220) per code'},
  key='BART768 vocabulary embedding standardized per dimension with train selected-slot frequency weights',standardize='per code dimension, train selected-slot weights',
  injection='normalized EEG (2520) + amplitude * code at selected slots, masked by raw-EEG finite mask; before probe nuisance regression',
  shuffle_code='donor EEG + donor own code at its own slot (code belongs to the EEG row), paired with the recipient target (X4 convention)',
  dose='amplitude from natural-EEG train full-eligible-trial component_ratio (EA definition) = rho; same amplitude for shuffle+code',
  revision=dict(version='v3 (2026-12-20)',change='Added sign-randomized code S as first candidate (order S,Q,F1,F2,F3,F5); gate and rest unchanged',reason='Per-word fixed codes (Q, Fourier) can be memorized by ridge over a finite 2,201-word vocabulary; observed on synthetic data before any Y4 real-data result',real_data_results_seen=False),
  gate=dict(split='validation',rho=GATE_RHO,nuisance='raw (pre-nuisance)',mlp_seed=GATE_SEED,rule='ridge val top-1 <= chance + 0.05 AND MLP val top-1 >= 0.80; first passing code in order S,Q,F1,F2,F3,F5; none -> stop, report table, no tuning',
   note='validation is also used for ridge alpha / MLP early stopping (same as X4); gate is a selection rule, not a test statistic',diagnostic='component-only (no EEG) ridge/MLP val top-1 recorded, not used; for S also MLP val top-1 at rho 10% (interpretation only)'),
  main=dict(rhos=RHOS,conditions=['code (EEG+code)','shuffle_code'],probes=['ridge (deterministic; one fit reused for each seed)','mlp'],nuisance=[False,True]),
  mlp='Linear(in,512) GELU Dropout(0.1) Linear(512,768); AdamW; grid lr {1e-3,3e-4} x wd {0,1e-4}; batch 256; patience 8; max 100; min val MSE (X4 identical)',
  ridge='R9-word ridge: alphas 0.1..1000 on val MSE (identical)',metric='within-sentence top-1 (test), chance ~15.3%',
  bootstrap='5000 crossed subject x sentence weights (seed 20261215, X4 identical) x training-seed resampling (seed 20261217)',
  detection_rule='detected = 95% CI lower bound of (code - shuffle_code) top-1 > 0 (operational definition fixed before results)',
  decision=['primary: pre-nuisance (same as gate); residualized reported as secondary with the same rule',
   'some rho with MLP detected and ridge not detected -> MLP detects this nonlinear code at that rho',
   'MLP detects at no rho -> MLP nonlinear sensitivity not confirmed for this code',
   'MLP detects only where ridge also detects -> code is not linearly hidden on test at those doses; no nonlinear-specific claim'],
  scope='one family of nonlinear codes; never "all nonlinear information"',source_sha256=r.sha(r.S),wrapper_sha256=r.sha(Path(__file__)),r9word_sha256=r.sha(Path(r.__file__)),
  embedding_sha256=S['ed']['vocab_embeddings_sha256'],base_keys_sha256=S['d']['keys_sha256'])
 write(O/'design.json',design)
 # ---------------- selection gate ----------------
 table=[];chosen=None
 for name,sigma in CODES:
  tab,h=code_table(name,sigma,S['K'],S['counts']);rec,don=components(S,tab,signed=(sigma=='sign'));amps,diag=dose(S,rec,don);a=amps[GATE_RHO]
  Xc={p:S['X']['eeg'][p]+a*rec[p] for p in P}
  pr,rs=ridge(Xc,Yraw);_,_,_,rt,ch=top1(pr['val'],Yraw['val'],gr['val'])
  pm,ms=mlp(Xc,Yraw,GATE_SEED);_,_,_,mt,_=top1(pm['val'],Yraw['val'],gr['val'])
  qr,_=ridge(rec,Yraw);_,_,_,crt,_=top1(qr['val'],Yraw['val'],gr['val'])
  qm,_=mlp(rec,Yraw,GATE_SEED);_,_,_,cmt,_=top1(qm['val'],Yraw['val'],gr['val'])
  passed=bool(rt<=ch+GATE_RIDGE_MARGIN and mt>=GATE_MLP_MIN)
  d10=None
  if sigma=='sign':
   X10={p:S['X']['eeg'][p]+amps[DIAG_RHO]*rec[p] for p in P};p10,_=mlp(X10,Yraw,GATE_SEED);d10=top1(p10['val'],Yraw['val'],gr['val'])[3];del X10
  row=dict(code=name,sigma=None if sigma in (None,'sign') else sigma,rng_sha256=h,amplitude_rho3=a,val_chance=ch,ridge_val_top1=rt,mlp_val_top1=mt,passed=passed,diag_component_only_ridge_val_top1=crt,diag_component_only_mlp_val_top1=cmt,diag_S_mlp_val_top1_rho10=d10,ridge_alpha=rs['alpha'],mlp_lr=ms['lr'],mlp_wd=ms['wd'],mlp_best_epoch=ms['best_epoch'])
  table.append(row);print('GATE',json.dumps(row),flush=True);write(O/'code_selection.json',table)
  del Xc
  if passed:chosen=(name,sigma,tab,rec,don,amps,diag);break
  del rec,don
 with (O/'code_selection.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
 if chosen is None:
  write(O/'COMPLETE.json',dict(execution_status='COMPLETE',outcome='NO_CODE_PASSED_GATE',codes_tried=len(table),scientific_validation='PENDING',note='Stopped by pre-fixed rule; no tuning. Paper keeps "MLP probe (sensitivity confirmed with linear codes)".'))
  (O/'COMPLETE').write_text('NO_CODE_PASSED_GATE\n');return
 name,sigma,tab,rec,don,amps,diag=chosen
 write(O/'dose.json',dict(code=name,amplitudes={str(k):v for k,v in amps.items()},diagnostics_train_full_eligible_trials=diag))
 # ---------------- main runs ----------------
 W=boot_weights(S);g=gr['test'];hits={};rows=[]
 def record(key,pred,yy,meta):
  h,v,n,t,ch=top1(pred,yy['test'],g);agg=np.bincount(g,weights=h*v,minlength=602);den=np.bincount(g,weights=v,minlength=602);b=W@agg/(W@den);assert np.isfinite(b).all()
  hits[key]=b;rows.append(dict(**meta,top1=t,chance=ch,ci_low=float(np.quantile(b[1:],.025)),ci_high=float(np.quantile(b[1:],.975))))
  write(O/'partial_results.json',rows);print('FINISHED',json.dumps(rows[-1]),flush=True)
 for resid in (False,True):
  yy=Yres if resid else Yraw
  for rho in RHOS:
   a=amps[rho]
   for cond,base,comp in (('code','eeg',rec),('shuffle_code','shuffle',don)):
    xx=transform({p:S['X'][base][p]+a*comp[p] for p in P},S['D'],resid)
    pr,sel=ridge(xx,yy);write(O/f'ridge_{cond}_rho{rho}_resid{int(resid)}_selection.json',sel)
    for s in SEEDS:record(('ridge',cond,rho,resid,s),pr['test'],yy,dict(probe='ridge',condition=cond,rho=rho,nuisance_removed=resid,seed=s,note='deterministic; same fit for all seeds'))
    for s in SEEDS:
     print('RUNNING mlp',cond,rho,resid,s,flush=True);pm,sel=mlp(xx,yy,s);write(O/f'mlp_{cond}_rho{rho}_resid{int(resid)}_seed{s}_selection.json',sel)
     record(('mlp',cond,rho,resid,s),pm['test'],yy,dict(probe='mlp',condition=cond,rho=rho,nuisance_removed=resid,seed=s,lr=sel['lr'],wd=sel['wd'],best_epoch=sel['best_epoch']))
    del xx
 with (O/'results.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=sorted({k for r_ in rows for k in r_}));w.writeheader();w.writerows(rows)
 ix=np.random.default_rng(SEED_BOOT).integers(3,size=(5000,3));cols=np.arange(1,5001)[:,None]
 def agg(dd):dd=np.stack(dd);b=dd[ix,cols].mean(1);return float(dd[:,0].mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975))
 contrasts=[];det={}
 for resid in (False,True):
  for rho in RHOS:
   for probe in ('ridge','mlp'):
    m_,lo,hi=agg([hits[probe,'code',rho,resid,s]-hits[probe,'shuffle_code',rho,resid,s] for s in SEEDS])
    det[probe,rho,resid]=lo>0;contrasts.append(dict(contrast='code-shuffle_code',probe=probe,rho=rho,nuisance_removed=resid,mean=m_,ci_low=lo,ci_high=hi,detected=lo>0))
   m_,lo,hi=agg([hits['mlp','code',rho,resid,s]-hits['ridge','code',rho,resid,s] for s in SEEDS])
   contrasts.append(dict(contrast='mlp-ridge (code)',probe='mlp-ridge',rho=rho,nuisance_removed=resid,mean=m_,ci_low=lo,ci_high=hi,detected=None))
   m_,lo,hi=agg([(hits['mlp','code',rho,resid,s]-hits['mlp','shuffle_code',rho,resid,s])-(hits['ridge','code',rho,resid,s]-hits['ridge','shuffle_code',rho,resid,s]) for s in SEEDS])
   contrasts.append(dict(contrast='(code-shuffle) mlp minus ridge',probe='mlp-ridge',rho=rho,nuisance_removed=resid,mean=m_,ci_low=lo,ci_high=hi,detected=None))
 with (O/'contrasts.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(contrasts[0]));w.writeheader();w.writerows(contrasts)
 decisions={}
 for resid in (False,True):
  only=[rho for rho in RHOS if det['mlp',rho,resid] and not det['ridge',rho,resid]];anym=[rho for rho in RHOS if det['mlp',rho,resid]]
  code='mlp_detects_nonlinear' if only else 'mlp_not_confirmed' if not anym else 'not_linearly_hidden_on_test'
  decisions['residualized' if resid else 'raw_primary']=dict(decision=code,mlp_only_rhos=only,mlp_detected_rhos=anym,ridge_detected_rhos=[rho for rho in RHOS if det['ridge',rho,resid]])
 write(O/'summary.json',dict(code=name,sigma=sigma,gate=table,amplitudes={str(k):v for k,v in amps.items()},results=rows,contrasts=contrasts,decisions=decisions,design=design,scientific_validation='PENDING'))
 write(O/'COMPLETE.json',dict(execution_status='COMPLETE',outcome='CODE_SELECTED',code=name,fits=len(rows),scientific_validation='PENDING'));(O/'COMPLETE').write_text('Y4 complete\n')
if __name__=='__main__':main()
