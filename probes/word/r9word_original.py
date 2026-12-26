"""R9-word: exact EA1 slots and EA4 targets. Run on one visible GPU."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import ast, csv, json, hashlib, importlib.util, os
from pathlib import Path
import numpy as np
import torch
H=_paths.WORK; V=H/'followup'; O=V/'R9word'; P=('train','val','test'); S=_paths.code('train_bart_final.py'); C=H/'stage'; E4=V/'EA_followup_1214/EA4_aligned_1215'; A=(.1,1.,10.,100.,1000.)
assert torch.cuda.is_available() and torch.cuda.device_count()==1
DVC='cuda:0'; torch.backends.cuda.matmul.allow_tf32=False

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p); t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2,allow_nan=False)); t.replace(p)
def fit_predict(X,Y):
 # Probe standardization, ridge, and selection all use train/val only.
 tr=torch.as_tensor(X['train'],device=DVC,dtype=torch.float64); y=torch.as_tensor(Y['train'],device=DVC,dtype=torch.float64)
 mu=tr.mean(0); sd=tr.std(0,unbiased=False).clamp_min(1e-8); tr=(tr-mu)/sd; ym=y.mean(0); y=y-ym
 G=tr.T@tr; scale=G.diag().sum().clamp_min(1e-8)/len(tr); G/=scale; cross=tr.T@y/scale
 vx=(torch.as_tensor(X['val'],device=DVC,dtype=torch.float64)-mu)/sd; vy=torch.as_tensor(Y['val'],device=DVC,dtype=torch.float64); best=None; grid=[]
 for a in A:
  g=G.clone();g.diagonal().add_(a);w=torch.linalg.solve(g,cross);loss=float(((vx@w+ym-vy)**2).mean());grid.append([a,loss]);del g
  if best is None or loss<best[0]:best=(loss,a,w)
 tx=(torch.as_tensor(X['test'],device=DVC,dtype=torch.float64)-mu)/sd
 return (tx@best[2]+ym).cpu().numpy(),best[1],grid

def within(pred,truth,grp):
 h=np.zeros(len(grp)); sizes=np.bincount(grp,minlength=602); valid=sizes[grp]>1
 for g in np.unique(grp):
  ids=np.flatnonzero(grp==g); a=pred[ids];b=truth[ids];s=(a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12))@(b/np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12)).T
  ties=np.isclose(s,s.max(1)[:,None],atol=1e-7,rtol=0);h[ids]=np.diag(ties)/ties.sum(1)
 return h,valid,sizes

def rank_vocab(pred,labels,emb,design,beta,lengths,freq):
 # Candidate-specific central lexical covariates. No true central-word length/frequency in candidate score.
 # Residualized evaluation is conditional on reference-derived neighbor covariates and on nuisance-controlled features.
 B=torch.as_tensor(emb,device=DVC,dtype=torch.float64)
 if beta is not None:
  bt=torch.as_tensor(beta,device=DVC,dtype=torch.float64);B=B-torch.as_tensor(lengths,device=DVC)[:,None]*bt[5]-torch.as_tensor(freq,device=DVC)[:,None]*bt[6]
 rr=[];hh=[];bs=(B*B).sum(1)
 for lo in range(0,len(pred),128):
  hi=min(lo+128,len(pred));a=torch.as_tensor(pred[lo:hi],device=DVC,dtype=torch.float64);dena=a.norm(dim=1).clamp_min(1e-12)[:,None]
  if beta is not None:
   d=design[lo:hi].copy();d[:,5:7]=0;c=torch.as_tensor(d,device=DVC,dtype=torch.float64)@bt;num=a@B.T-(a*c).sum(1)[:,None];nb=(bs[None,:]+(c*c).sum(1)[:,None]-2*c@B.T).clamp_min(1e-24).sqrt()
  else:num=a@B.T;nb=bs.clamp_min(1e-24).sqrt()[None,:]
  scores=num/(dena*nb);ans=torch.as_tensor(labels[lo:hi],device=DVC);v=scores[torch.arange(hi-lo,device=DVC),ans];tie=(scores-v[:,None]).abs()<=1e-7;gt=(scores>v[:,None]+1e-7).sum(1);nt=tie.sum(1);rr.extend((1+gt+(nt-1)/2).cpu().tolist());hh.extend(((gt==0)/nt).cpu().tolist())
 return np.asarray(rr),np.asarray(hh)

def bootstats(pred,y,h,valid,rank,vhit,grp,weights):
 n=np.bincount(grp,minlength=602);nv=np.bincount(grp,weights=valid,minlength=602);e=np.bincount(grp,weights=((pred-y)**2).sum(1),minlength=602);ss=np.bincount(grp,weights=(y*y).sum(1),minlength=602);hs=np.bincount(grp,weights=h*valid,minlength=602);rs=np.bincount(grp,weights=rank,minlength=602);vs=np.bincount(grp,weights=vhit,minlength=602);sy=np.zeros((602,y.shape[1]));np.add.at(sy,grp,y)
 w=torch.as_tensor(weights,device=DVC,dtype=torch.float64);c=w@torch.as_tensor(n,device=DVC,dtype=torch.float64);s=w@torch.as_tensor(sy,device=DVC);base=w@torch.as_tensor(ss,device=DVC)-s.square().sum(1)/c
 out=torch.stack((1-(w@torch.as_tensor(e,device=DVC))/base,(w@torch.as_tensor(hs,device=DVC))/(w@torch.as_tensor(nv,device=DVC)),(w@torch.as_tensor(rs,device=DVC))/c,(w@torch.as_tensor(vs,device=DVC))/c),1).cpu().numpy();assert np.isfinite(out).all();return out

def main():
 assert not O.exists(),O
 prev=_paths.code('EA_followup_1214_gpu67.py');assert sha(prev)=='eb6089cd69762d7fb212ff4aa864ebc3a82cc967fbaac3f37e0d8b18743059e9';spec=importlib.util.spec_from_file_location('ea',prev);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);f,m,path,d,z=a.checked(42); data,donors=m.load_data();mu,sd,norm=m.exact_normalizer(data);assert np.array_equal(mu,z['mu']) and np.array_equal(sd,z['sd'])
 tree=ast.parse(S.read_text());fit=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fit_stats'];ns={'np':np,'data':data};exec(compile(ast.Module(body=fit,type_ignores=[]),str(S),'exec'),ns);gm,gs=ns['fit_stats']('eye',4)
 vocab=d['vocabulary']; ix={w:i for i,w in enumerate(vocab)}; freq=np.log1p([d['train_word_frequency'][w] for w in vocab]);length=np.asarray([len(w) for w in vocab],float);E={'PCA4':z['vocab_keys'].astype(float),'BART768':np.load(E4/'designs/seed42/vocab_embeddings.npy',allow_pickle=False).astype(float)};ed=read(E4/'designs/seed42/design.json');assert ed['vocabulary']==vocab and ed['base_keys_sha256']==d['keys_sha256'];assert sha(E4/'designs/seed42/vocab_embeddings.npy')==ed['vocab_embeddings_sha256']
 X={k:{} for k in ('eeg','eye','combined','shuffle','length_position','oracle')}; D={};L={};G={};T={};Ssub={}; amp=a.get_dose(f,path,d,z,42,'0.003')
 for p in P:
  ids,mp=donors[p];assert np.array_equal(ids,z[p+'_eligible']) and np.array_equal([mp[i] for i in ids],z[p+'_donors']);ls=[];ds=[];gs2=[];text=[];sub=[];xx={k:[] for k in X}
  for q,i in enumerate(ids):
   r=data[p][i]; donor=data[p][mp[i]];lo,hi=z[p+'_offsets'][i:i+2];de=z[p+'_design'][lo:hi];k=z[p+'_keys'][lo:hi];ok=de[:,0]!=0; tokens=[m.word(t) for t in r['text'].split()];assert len(tokens)==r['length']==hi-lo;assert np.array_equal(ok,np.asarray(r['observed'],bool)&np.array([t in ix for t in tokens]));eg=norm(r['eeg'],mu,sd);ey=norm(r['eye'],gm,gs);sh=norm(donor['eeg'],mu,sd);inj=(eg+amp*m.component(r,k,de,z['Q'],z['W'])).astype(np.float32);pos=np.arange(len(tokens));lp=np.column_stack(([len(t) for t in tokens],np.full(len(tokens),len(tokens)),pos,pos/max(1,len(tokens)-1)))
   for name,val in [('eeg',eg),('eye',ey),('combined',np.column_stack([eg,ey])),('shuffle',sh),('length_position',lp),('oracle',inj)]:xx[name].append(val[ok].astype(np.float32))
   ls.extend(ix[t] for t,on in zip(tokens,ok) if on);ds.append(de[ok]);gs2.extend([q]*int(ok.sum()));text.append(r['text']);sub.append(r['subject'])
  for name in X:X[name][p]=np.concatenate(xx[name]);
  D[p]=np.concatenate(ds).astype(float);L[p]=np.array(ls);G[p]=np.array(gs2);T[p]=text;Ssub[p]=sub
 assert [len(T[p]) for p in P]==[3213,574,602] and len(L['test'])==3650 and len(set(T['test']))==51
 original=np.load(V/'EA_followup_1214/EA1/rho0.003_eeg_seed42/word_probe.npz',allow_pickle=False);assert np.array_equal(G['test'],original['query_index']);assert np.array_equal(np.array(Ssub['test'])[G['test']],original['subject']);assert np.array_equal(np.array(T['test'])[G['test']],original['reference'])
 Y0={p:E['PCA4'][L[p]] for p in P};beta=np.linalg.lstsq(D['train'],Y0['train'],rcond=1e-10)[0];Y={p:Y0[p]-D[p]@beta for p in P};assert np.allclose(Y['test'],original['target'],atol=1e-6)
 pr,alpha,grid=fit_predict(X['oracle'],Y);h,v,n=within(pr,Y['test'],G['test']);gate=float(h[v].mean());print('EA1 ORACLE REPLAY TOP1',gate,flush=True);assert gate>=.99,gate
 del X['oracle'];O.mkdir();write(O/'design.json',{'seed':42,'source_sha256':sha(S),'wrapper_sha256':sha(__file__),'ea1_keys_sha256':d['keys_sha256'],'ea4_embedding_sha256':ed['vocab_embeddings_sha256'],'n_slots':{p:len(L[p]) for p in P},'n_sentences':{p:len(set(T[p])) for p in P},'alphas':A,'ea1_oracle_gate_top1':gate,'nuisance':'ordinary train-only residualization of normalized probe X and target Y on same 13 EA1 columns; conditional on reference-derived covariates, not deployment decoding; no target nuisance used in unconditional raw ranks','vocab_rank':'all training-vocabulary items; residualized ranking adjusts each candidate central length/frequency and conditions on neighbor metadata; tied ranks averaged','length_position':'word length, sentence length, slot position, relative position','bootstrap':'5000 crossed subjects and sentences; fixed seed and split'})
 su,si=np.unique(Ssub['test'],return_inverse=True);st,ti=np.unique(T['test'],return_inverse=True);rng=np.random.default_rng(20261215);ws=[np.ones(602)]
 while len(ws)<5001:
  w=np.bincount(rng.integers(len(su),size=len(su)),minlength=len(su))[si]*np.bincount(rng.integers(len(st),size=len(st)),minlength=len(st))[ti]
  if w.sum():ws.append(w)
 rows=[];arr={};names=['r2','within_sentence_top1','vocab_mean_rank','vocab_top1']
 for name,xx in X.items():
  for resid in (False,True):
   bx=np.linalg.lstsq(D['train'],xx['train'],rcond=1e-10)[0] if resid else None;px={p:xx[p]-D[p]@bx for p in P} if resid else xx
   for target,emb in E.items():
    raw={p:emb[L[p]] for p in P};by=np.linalg.lstsq(D['train'],raw['train'],rcond=1e-10)[0] if resid else None;yy={p:raw[p]-D[p]@by for p in P} if resid else raw
    pr,alpha,grid=fit_predict(px,yy);h,valid,sizes=within(pr,yy['test'],G['test']);rank,vhit=rank_vocab(pr,L['test'],emb,D['test'],by,length,freq);vals=bootstats(pr,yy['test'],h,valid,rank,vhit,G['test'],np.asarray(ws));k=f'{name}_{int(resid)}_{target}';arr[k]=vals
    row={'input':name,'nuisance_removed':resid,'target':target,'alpha':alpha,'n_words':len(pr),'within_chance':float(np.mean(1/sizes[G['test'][valid]])),'vocab_size':len(vocab)}
    for j,nm in enumerate(names):row.update({nm:float(vals[0,j]),nm+'_lo':float(np.quantile(vals[1:,j],.025)),nm+'_hi':float(np.quantile(vals[1:,j],.975))})
    rows.append(row);np.savez_compressed(O/(k+'.npz'),prediction=pr,target=yy['test'],query_index=G['test'],top1=h,valid=valid,vocab_rank=rank,vocab_top1=vhit,subject=np.array(Ssub['test'])[G['test']],reference=np.array(T['test'])[G['test']]);print('R9-WORD',json.dumps(row),flush=True)
 assert len(rows)==20
 contrasts=[]
 for target in E:
  for resid in (0,1):
   for left,right in [('eeg','shuffle'),('eeg','length_position'),('combined','eye')]:
    b=arr[f'{left}_{resid}_{target}']-arr[f'{right}_{resid}_{target}'];contrasts.append({'target':target,'nuisance_removed':bool(resid),'contrast':left+'-'+right,'mean':b[0].tolist(),'ci95':np.quantile(b[1:],[.025,.975],axis=0).tolist()})
 with (O/'results.csv').open('x') as f2:w=csv.DictWriter(f2,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write(O/'summary.json',{'results':rows,'contrasts':contrasts,'contrast_metrics':names,'ea1_gate_top1':gate,'scientific_validation':'PENDING'})
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,axs=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
 for ax,target in zip(axs,E):
  for j,resid in enumerate((False,True)):
   q=[r for r in rows if r['target']==target and r['nuisance_removed']==resid];x=np.arange(len(q))+(j-.5)*.22;y=np.array([r['within_sentence_top1'] for r in q]);lo=np.array([r['within_sentence_top1_lo'] for r in q]);hi=np.array([r['within_sentence_top1_hi'] for r in q]);ax.errorbar(x,y,yerr=np.maximum(0,[y-lo,hi-y]),fmt='o',label='residualized' if resid else 'raw',capsize=3)
  ax.axhline(gate,ls='--',color='gray',label='PCA4 oracle replay');ax.set_title(target);ax.set_xticks(range(5),list(X),rotation=25);ax.legend(fontsize=8)
 axs[0].set_ylabel('Within-sentence top-1');fig.tight_layout();fig.savefig(O/'word_probe.png',dpi=180);plt.close(fig);write(O/'COMPLETE.json',{'execution_status':'COMPLETE','conditions':20,'scientific_validation':'PENDING'});print('R9-WORD COMPLETE',flush=True)
if __name__=='__main__':main()
