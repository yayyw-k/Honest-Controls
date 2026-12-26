"""X4. Fixed R9-word data/design (seed42); MLP training seeds 42,123,312.
All architecture and selection choices fixed before execution; do not relax sensitivity gates.
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import ast,csv,hashlib,json,os,sys,importlib.util
from pathlib import Path
import numpy as np
import torch
from torch import nn
import r9word_original as r
_paths.use('decision.py')
from decision import POLICY,POLICY_HASH,classify
P=r.P;V=r.V;O=V/'R9word_MLP_1217_v2'
SEEDS=(42,123,312);INPUTS=('eeg','eye','shuffle','length_position')
GRID=((.001,0),(.001,.0001),(.0003,0),(.0003,.0001))
BATCH=256;MAX_EPOCHS=100;PATIENCE=8;DEVICE='cuda:0'
def write(p,v):r.write(p,v)
def fit(X,Y,seed):
 torch.backends.cuda.matmul.allow_tf32=False
 tr=torch.as_tensor(X['train'],device=DEVICE,dtype=torch.float32);ty=torch.as_tensor(Y['train'],device=DEVICE,dtype=torch.float32)
 mu=tr.mean(0);sd=tr.std(0,unbiased=False).clamp_min(1e-8);tr=(tr-mu)/sd
 va=(torch.as_tensor(X['val'],device=DEVICE,dtype=torch.float32)-mu)/sd;vy=torch.as_tensor(Y['val'],device=DEVICE,dtype=torch.float32)
 best=None;grid=[]
 for lr,wd in GRID:
  torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
  model=nn.Sequential(nn.Linear(tr.shape[1],512),nn.GELU(),nn.Dropout(.1),nn.Linear(512,ty.shape[1])).to(DEVICE)
  opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd);local=None;stale=0
  rg=torch.Generator(device=DEVICE).manual_seed(seed)
  hist=[]
  for epoch in range(1,MAX_EPOCHS+1):
   model.train()
   for idx in torch.randperm(len(tr),generator=rg,device=DEVICE).split(BATCH):
    opt.zero_grad(set_to_none=True);loss=(model(tr[idx])-ty[idx]).square().mean();loss.backward();opt.step()
   model.eval()
   with torch.no_grad():loss=float((model(va)-vy).square().mean())
   assert np.isfinite(loss)
   hist.append(loss)
   if local is None or loss<local[0]:
    local=(loss,epoch,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()});stale=0
   else:stale+=1
   if stale>=PATIENCE:break
  grid.append(dict(lr=lr,wd=wd,best_epoch=local[1],val_loss=local[0],history=hist))
  if best is None or local[0]<best[0]:best=(*local,lr,wd)
 model.load_state_dict(best[2]);model.eval()
 with torch.no_grad():pred=model((torch.as_tensor(X['test'],device=DEVICE,dtype=torch.float32)-mu)/sd).cpu().numpy().astype(float)
 return pred,dict(lr=best[3],wd=best[4],best_epoch=best[1],val_loss=best[0],grid=grid)
class Moments:
 """Original EA4 full eligible-trial slots variance definition, plus selected-slot diagnostics."""
 def __init__(self):
  self.n=0;self.sx=np.zeros(2520);self.sj=np.zeros(2520);self.xx=np.zeros(2520);self.jj=np.zeros(2520);self.xj=np.zeros(2520)
 def add(self,x,y):
  assert x.shape==y.shape and x.shape[1]==2520
  if not len(x):return
  x=x.astype(np.float64);j=y.astype(np.float64)-x
  self.n+=len(x);self.sx+=x.sum(0);self.sj+=j.sum(0);self.xx+=(x*x).sum(0);self.jj+=(j*j).sum(0);self.xj+=(x*j).sum(0)
 def result(self):
  n=self.n;vx=float(np.mean(self.xx/n-(self.sx/n)**2));vj=float(np.mean(self.jj/n-(self.sj/n)**2));cv=float(np.mean(self.xj/n-self.sx*self.sj/n**2));assert vx>0 and vj>0
  return dict(n_slots=n,base_variance=vx,component_variance=vj,covariance=cv,component_ratio=vj/(vx+vj),combined_variance_ratio=vj/(vx+vj+2*cv))
def prepare():
 # R9-word assembly preserved: same data loader, train normalizers, slot mask,
 # donor map, vocabulary, nuisance design, and held-out row order. Add raw-space
 # target-specific oracle inputs BEFORE the probe's nuisance transform.
 assert r.sha(r.S)=='3099f2d2c37cb58e074158b18cb35420a06cde91459860368af4a66bc0a9ab74'
 prev=_paths.code('EA_followup_1214_gpu67.py');assert r.sha(prev)=='eb6089cd69762d7fb212ff4aa864ebc3a82cc967fbaac3f37e0d8b18743059e9'
 spec=importlib.util.spec_from_file_location('ea',prev);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);f,m,path,d,z=a.checked(42)
 data,donors=m.load_data();mu,sd,norm=m.exact_normalizer(data);assert np.array_equal(mu,z['mu']) and np.array_equal(sd,z['sd'])
 tree=ast.parse(r.S.read_text());fitfn=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fit_stats'];assert len(fitfn)==1
 ns={'np':np,'data':data};exec(compile(ast.Module(body=fitfn,type_ignores=[]),str(r.S),'exec'),ns);gm,gs=ns['fit_stats']('eye',4)
 vocab=d['vocabulary'];ix={w:i for i,w in enumerate(vocab)};freq=np.log1p([d['train_word_frequency'][w] for w in vocab]);length=np.asarray([len(w) for w in vocab],float)
 ep=r.E4/'designs/seed42';ed=r.read(ep/'design.json')
 assert ed['vocabulary']==vocab and ed['base_keys_sha256']==d['keys_sha256'] and ed['base_design_sha256']==r.sha(path/'design.json')
 assert ed['seed']==42 and ed['rho']==.3 and ed['source_sha256']==r.sha(r.S)
 assert ed['wrapper_sha256']==r.sha(_paths.code('ea4_original.py'))
 assert all(v['projection_cosine']>=.90 for v in ed['alignment'].values())
 assert r.sha(ep/'vocab_embeddings.npy')==ed['vocab_embeddings_sha256']
 for mode in ('eeg','shuffle'):
  t=r.E4/'runs'/f'rho0.3_{mode}_seed42';assert (t/'COMPLETE').is_file()
  rep=r.read(t/'run_report.json');assert rep['design_sha256']==r.sha(ep/'design.json')
 E={'PCA4':z['vocab_keys'].astype(float),'BART768':np.load(ep/'vocab_embeddings.npy',allow_pickle=False).astype(float)}
 assert E['PCA4'].shape==(len(vocab),4) and E['BART768'].shape==(len(vocab),768)
 amp=a.get_dose(f,path,d,z,42,'0.003')
 # Scale EA4's *already computed* same seed42 BART-space raw component
 # from its recorded train variance ratio to .003. No test statistic in scaling.
 rho=POLICY['X4']['nominal_oracle_rho'];old=float(ed['diagnostics']['train']['eeg']['component_ratio']);assert abs(old-.3)<5e-5
 bamp=float(ed['amplitude'])*np.sqrt((rho/(1-rho))/(old/(1-old)))
 bp={};component_hashes={}
 for p in P:
  fp=ep/f'{p}_component.npy';assert fp.is_file(),('required EA4 component absent; restore original; do not substitute',str(fp))
  h=r.sha(fp);assert h==ed['component_sha256'][p],('EA4 component hash mismatch',p)
  bp[p]=np.load(fp,mmap_mode='r',allow_pickle=False);assert bp[p].shape==(len(z[p+'_design']),2520);component_hashes[p]=h
 names=(*INPUTS,'PCA4_oracle','PCA4_oracle_shuffle','BART768_oracle','BART768_oracle_shuffle')
 X={k:{} for k in names};D={};L={};G={};T={};Ssub={};dose_diag={}
 for p in P:
  ids,mp=donors[p];assert np.array_equal(ids,z[p+'_eligible']) and np.array_equal([mp[i] for i in ids],z[p+'_donors'])
  ls=[];ds=[];gs2=[];text=[];sub=[];xx={k:[] for k in X};mom={k:{s:Moments() for s in ('full_eligible_trials','recipient_selected_slots')} for k in names[4:]}
  for q,i in enumerate(ids):
   rr=data[p][i];jj=mp[i];don=data[p][jj];lo,hi=z[p+'_offsets'][i:i+2];dlo,dhi=z[p+'_offsets'][jj:jj+2]
   de=z[p+'_design'][lo:hi];k=z[p+'_keys'][lo:hi];ok=de[:,0]!=0;tokens=[m.word(t) for t in rr['text'].split()];assert len(tokens)==rr['length']==hi-lo==dhi-dlo
   assert np.array_equal(ok,np.asarray(rr['observed'],bool)&np.array([t in ix for t in tokens]))
   eg=norm(rr['eeg'],mu,sd);ey=norm(rr['eye'],gm,gs);sh=norm(don['eeg'],mu,sd)
   # Oracle belongs to the EEG row, not to recipient labels after shuffling.
   # The component already incorporates the historical EA1/EA4 mask-aware
   # correction. The probe's further nuisance regression is downstream.
   cp=m.component(rr,k,de,z['Q'],z['W']);dp=m.component(don,z[p+'_keys'][dlo:dhi],z[p+'_design'][dlo:dhi],z['Q'],z['W'])
   cb=np.asarray(bp[p][lo:hi],dtype=np.float64);db=np.asarray(bp[p][dlo:dhi],dtype=np.float64)
   assert cp.shape==dp.shape==cb.shape==db.shape==eg.shape==sh.shape
   assert np.all(cb[~np.isfinite(rr['eeg'])]==0) and np.all(db[~np.isfinite(don['eeg'])]==0)
   inj=(eg+amp*cp).astype(np.float32);si=(sh+amp*dp).astype(np.float32);bi=(eg+bamp*cb).astype(np.float32);bs=(sh+bamp*db).astype(np.float32)
   pos=np.arange(len(tokens));lp=np.column_stack(([len(t) for t in tokens],np.full(len(tokens),len(tokens)),pos,pos/max(1,len(tokens)-1)))
   for name,val in [('eeg',eg),('eye',ey),('shuffle',sh),('length_position',lp),('PCA4_oracle',inj),('PCA4_oracle_shuffle',si),('BART768_oracle',bi),('BART768_oracle_shuffle',bs)]:
    xx[name].append(val[ok].astype(np.float32))
    if name in mom:
     base=sh if name.endswith('_shuffle') else eg
     mom[name]['full_eligible_trials'].add(base,val)
     mom[name]['recipient_selected_slots'].add(base[ok],val[ok])
   ls.extend(ix[t] for t,on in zip(tokens,ok) if on);ds.append(de[ok]);gs2.extend([q]*int(ok.sum()));text.append(rr['text']);sub.append(rr['subject'])
  for name in X:X[name][p]=np.concatenate(xx[name])
  D[p]=np.concatenate(ds).astype(float);L[p]=np.array(ls);G[p]=np.array(gs2);T[p]=text;Ssub[p]=sub
  dose_diag[p]={k:{s:v.result() for s,v in vs.items()} for k,vs in mom.items()}
  print('PREPARED',p,len(L[p]),flush=True)
 assert [len(T[p]) for p in P]==[3213,574,602] and len(L['test'])==3650 and len(set(T['test']))==51
 original=np.load(V/'EA_followup_1214/EA1/rho0.003_eeg_seed42/word_probe.npz',allow_pickle=False)
 assert np.array_equal(G['test'],original['query_index']) and np.array_equal(np.array(Ssub['test'])[G['test']],original['subject']) and np.array_equal(np.array(T['test'])[G['test']],original['reference'])
 y0={p:E['PCA4'][L[p]] for p in P};by=np.linalg.lstsq(D['train'],y0['train'],rcond=1e-10)[0];assert np.allclose(y0['test']-D['test']@by,original['target'],atol=1e-6)
 for key in ('PCA4_oracle','BART768_oracle'):
  actual=dose_diag['train'][key]['full_eligible_trials']['component_ratio']
  assert abs(actual-rho)<5e-5,('pre-nuisance dose failed',key,actual,rho)
 oracle=dict(nominal_rho=rho,injection_stage='normalized EEG before probe nuisance regression',pca4_amplitude=float(amp),bart768_amplitude=float(bamp),bart768_original_amplitude=ed['amplitude'],bart768_original_train_ratio=old,bart768_component_sha256=component_hashes,bart768_source_design_sha256=r.sha(ep/'design.json'),base_keys_sha256=d['keys_sha256'],dose_diagnostics_before_probe_nuisance=dose_diag)
 return X,D,L,G,T,Ssub,E,length,freq,d,ed,oracle
def transform(X,D,resid):
 beta=np.linalg.lstsq(D['train'],X['train'],rcond=1e-10)[0] if resid else None
 return ({p:X[p]-D[p]@beta for p in P} if resid else X),beta
def main():
 assert not O.exists(),O
 O.mkdir(parents=True)
 # Freeze policy before preparing input or examining any new predictions.
 write(O/'frozen_decision.json',dict(policy=POLICY['X4'],policy_sha256=POLICY_HASH))
 X,D,L,G,T,Ssub,E,length,freq,d,ed,oracle=prepare()
 write(O/'design.json',dict(data_seed=42,training_seeds=SEEDS,inputs=INPUTS,targets=list(E),nuisance=[False,True],architecture='Linear(in,512) GELU Dropout(0.1) Linear(512,target)',grid=GRID,optimizer='AdamW',batch_size=BATCH,max_epochs=MAX_EPOCHS,patience=PATIENCE,selection='strict minimum validation MSE across epochs/grid, ties first listed; train standardization; no test selection',frozen_policy=POLICY['X4'],policy_sha256=POLICY_HASH,oracle=oracle,oracle_shuffle='R9-word donor map; inject each donor own key/mask first; pair with recipient target',source_sha256=r.sha(r.S),r9word_source_sha256=r.sha(Path(r.__file__)),base_design_keys_sha256=d['keys_sha256'],embedding_sha256=ed['vocab_embeddings_sha256'],wrapper_sha256=r.sha(Path(__file__))))
 su,si=np.unique(Ssub['test'],return_inverse=True);st,ti=np.unique(T['test'],return_inverse=True);rng=np.random.default_rng(20261215);ws=[np.ones(602)]
 while len(ws)<5001:
  w=np.bincount(rng.integers(len(su),size=len(su)),minlength=len(su))[si]*np.bincount(rng.integers(len(st),size=len(st)),minlength=len(st))[ti]
  if w.sum():ws.append(w)
 W=np.asarray(ws);gr=G['test'];gate=[];gated={};gate_rows=[]
 # 4 settings × 3 seeds × matched/shuffle = 24 fits, no early stopping of the gate family.
 for target,emb in E.items():
  raw={p:emb[L[p]] for p in P}
  for resid in (False,True):
   yy,by=transform(raw,D,resid)
   a,_=transform(X[target+'_oracle'],D,resid);b,_=transform(X[target+'_oracle_shuffle'],D,resid)
   for seed in SEEDS:
    rec={}
    for name,px in [('oracle',a),('oracle_shuffle',b)]:
     print('RUNNING SENSITIVITY',target,resid,seed,name,flush=True)
     pr,sel=fit(px,yy,seed);h,v,n=r.within(pr,yy['test'],gr);chance=np.where(v,1/np.maximum(n[gr],1),0);diff=(h-chance)*v
     agg=np.bincount(gr,weights=diff,minlength=602);den=np.bincount(gr,weights=v,minlength=602);bs=W@agg/(W@den);assert np.isfinite(bs).all()
     rec[name]=dict(top1=float(h[v].mean()),chance=float(chance[v].mean()),paired_delta=float(bs[0]),ci95=np.quantile(bs[1:],[.025,.975]).tolist(),selection=sel)
     for q in range(602):
      ids=(gr==q)&v;gate_rows.append(dict(target=target,nuisance_removed=resid,seed=seed,condition=name,query_index=q,subject=Ssub['test'][q],reference=T['test'][q],n_candidates=int(n[q]),n_eligible_slots=int(ids.sum()),hit_sum=float(h[ids].sum()),chance_sum=float(chance[ids].sum())))
    ok=rec['oracle']['top1']>=POLICY['X4']['positive_gate_top1'] and rec['oracle_shuffle']['ci95'][0]<=0<=rec['oracle_shuffle']['ci95'][1]
    gated[target,resid,seed]=bool(ok);gate.append(dict(target=target,nuisance_removed=resid,seed=seed,passed=bool(ok),**rec));write(O/'sensitivity.json',gate);print('SENSITIVITY',target,resid,seed,ok,flush=True)
   del a,b
 assert len(gate)==12 and len(gated)==12
 with (O/'sensitivity_query_stats.csv').open('x') as f:w=csv.DictWriter(f,fieldnames=list(gate_rows[0]));w.writeheader();w.writerows(gate_rows)
 with (O/'sensitivity.csv').open('x') as f:
  fields=['target','nuisance_removed','seed','matched_top1','shuffle_top1','chance','shuffle_minus_chance_ci_low','shuffle_minus_chance_ci_high','passed'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for g in gate:w.writerow(dict(target=g['target'],nuisance_removed=g['nuisance_removed'],seed=g['seed'],matched_top1=g['oracle']['top1'],shuffle_top1=g['oracle_shuffle']['top1'],chance=g['oracle_shuffle']['chance'],shuffle_minus_chance_ci_low=g['oracle_shuffle']['ci95'][0],shuffle_minus_chance_ci_high=g['oracle_shuffle']['ci95'][1],passed=g['passed']))
 for k in list(X):
  if k not in INPUTS:del X[k]
 # Keep all 48 natural settings, including unsuccessful sensitivity settings;
 # mark the latter as sensitivity-unconfirmed, never cherry-pick seeds.
 rows=[];arr={};names=['r2','within_sentence_top1','vocab_mean_rank','vocab_top1']
 for name in INPUTS:
  for resid in (False,True):
   px,bx=transform(X[name],D,resid)
   for target,emb in E.items():
    yy,by=transform({p:emb[L[p]] for p in P},D,resid)
    for seed in SEEDS:
     k=f'{name}_{int(resid)}_{target}_{seed}';print('RUNNING',k,flush=True)
     pr,sel=fit(px,yy,seed);h,v,n=r.within(pr,yy['test'],gr);rank,vhit=r.rank_vocab(pr,L['test'],emb,D['test'],by,length,freq);vals=r.bootstats(pr,yy['test'],h,v,rank,vhit,gr,W);arr[k]=vals
     row=dict(input=name,nuisance_removed=resid,target=target,seed=seed,sensitivity_passed=gated[target,resid,seed],n_words=len(pr),within_chance=float(np.mean(1/n[gr[v]])),vocab_size=len(emb),lr=sel['lr'],wd=sel['wd'],best_epoch=sel['best_epoch'],val_loss=sel['val_loss'])
     for j,nm in enumerate(names):row.update({nm:float(vals[0,j]),nm+'_lo':float(np.quantile(vals[1:,j],.025)),nm+'_hi':float(np.quantile(vals[1:,j],.975))})
     rows.append(row);write(O/(k+'_selection.json'),sel)
     with (O/(k+'_slot_metrics.csv')).open('x') as f:
      w=csv.writer(f);w.writerow(['query_index','subject','reference','squared_error','target_energy','within_hit','valid','vocab_rank','vocab_hit'])
      w.writerows((int(g),Ssub['test'][g],T['test'][g],float(((a-b)**2).sum()),float((b*b).sum()),float(hit),int(valid),float(rank_),float(vh)) for g,a,b,hit,valid,rank_,vh in zip(gr,pr,yy['test'],h,v,rank,vhit))
     write(O/'partial_results.json',rows);print('FINISHED',k,flush=True)
   del px
 assert len(rows)==48
 with (O/'results.csv').open('x') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 ix=np.random.default_rng(20261217).integers(3,size=(5000,3));contrasts=[];margin_rows=[]
 for resid in (0,1):
  for target in E:
   ok=all(gated[target,bool(resid),s] for s in SEEDS)
   for right in ('shuffle','length_position','eye'):
    dd=np.stack([arr[f'eeg_{resid}_{target}_{s}']-arr[f'{right}_{resid}_{target}_{s}'] for s in SEEDS])
    b=dd[ix,np.arange(1,5001)[:,None]].mean(1);mean=dd[:,0].mean(0);ci=np.quantile(b,[.025,.975],axis=0)
    con=dict(target=target,nuisance_removed=bool(resid),contrast='eeg-'+right,mean=mean.tolist(),ci95=ci.tolist(),all_seed_sensitivity_passed=ok)
    if right=='shuffle':
     dec=classify(ci[0,1],ci[1,1],POLICY['X4']['delta'],ok);con['top1_prespecified_margin']=dec
     margin_rows.append(dict(target=target,nuisance_removed=bool(resid),mean_pp=float(mean[1]*100),ci_low_pp=float(ci[0,1]*100),ci_high_pp=float(ci[1,1]*100),delta_pp=2.0,**dec))
    contrasts.append(con)
 with (O/'margin_decisions.csv').open('x') as f:w=csv.DictWriter(f,fieldnames=list(margin_rows[0]));w.writeheader();w.writerows(margin_rows)
 write(O/'summary.json',dict(results=rows,contrasts=contrasts,metrics=names,sensitivity=gate,margin_decisions=margin_rows,frozen_policy=POLICY['X4'],policy_sha256=POLICY_HASH,inference='Fixed R9-word data split and donor mapping; paired crossed training seed/subject/reference bootstrap; 4 separate unadjusted comparison intervals; no family-wise equivalence claim; retain all seeds'))
 write(O/'COMPLETE.json',dict(execution_status='COMPLETE',conditions=48,sensitivity_fits=24,sensitivity_gate_pairs=12,sensitivity_passed_pairs=sum(gated.values()),scientific_validation='PENDING'))
if __name__=='__main__':main()
