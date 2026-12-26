import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import ast, csv, fcntl, hashlib, importlib.util, json, os, subprocess, sys, traceback
from collections import Counter
from pathlib import Path
import numpy as np
H=_paths.WORK; C=H/'stage'; V=H/'followup'; F=V/'EA_full_1214'; O=V/'EA_followup_1214'; SRC=_paths.code('train_bart_final.py'); BASE=_paths.code('EA_full_1214.py')
HASH='1760ba6600ffa6670ca4f33f7b3c894ca59155e2e1d232d85550b13786f69c24'; SH='3099f2d2c37cb58e074158b18cb35420a06cde91459860368af4a66bc0a9ab74'
P=('train','val','test'); LOW=('0','0.003','0.01','0.03'); HIGH=('0.1','0.3'); MODES=('eeg','shuffle'); SEEDS=(42,123,312); ALPHAS=(.01,.1,1.,10.)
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
 assert sha(BASE)==HASH and sha(SRC)==SH,'Original source hash differs; stop'
 spec=importlib.util.spec_from_file_location('ea_full',BASE);f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
 assert get(F/'COMPLETE.json')['runs']==40 and len(list((F/'runs').glob('*/COMPLETE')))==40
 return f
def checked(seed):
 f=load();m=f.mod();m.SEED=seed;path=f.design_path(seed);d=get(path/'design.json');z=dict(np.load(path/'keys.npz',allow_pickle=False));assert d['seed']==seed and d['source_sha256']==SH and d['keys_sha256']==sha(path/'keys.npz') and d['wrapper_sha256']==f.BASE_HASH
 for p in P:assert d['data_sha256'][p]==sha(f.ROOT/'data_v2'/f'{p}.pkl')
 return f,m,path,d,z
def get_dose(f,path,d,z,seed,rho):
 if rho=='0':return 0.
 dd=get(F/'designs'/f'dose{rho}_seed{seed}.json');assert dd['keys_sha256']==d['keys_sha256'] and dd['base_design_sha256']==sha(path/'design.json') and dd['wrapper_sha256']==HASH
 return float(dd['amplitude'])
def lock_gpu(g):
 f=(H/f'.acl_followup_gpu_{g}.lock').open('a+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 u,mem=[x.strip() for x in subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')];assert int(mem)<=200,(g,mem);return f,u

def ea1_run(rho,mode):
 import torch
 from torch.utils.data import Dataset,DataLoader
 from sklearn.feature_extraction.text import TfidfVectorizer
 from types import SimpleNamespace
 f,m,path,d,z=checked(42); data,donors=m.load_data();mu,sd,norm=m.exact_normalizer(data);assert np.array_equal(mu,z['mu']) and np.array_equal(sd,z['sd']);amp=get_dose(f,path,d,z,42,rho)
 # Extract the original dataset class only. No BART training, tokenizer or checkpoint load.
 s=SRC.read_text();edits=[('eeg = normalize(r["eeg"], em, es)','eeg = inject(normalize(r["eeg"], em, es), r, self.phase, i)'),('eeg = normalize(donor["eeg"], em, es)','eeg = inject(normalize(donor["eeg"], em, es), donor, self.phase, self.mapping[i])')]
 for a,b in edits:assert s.count(a)==1,a;s=s.replace(a,b)
 tree=ast.parse(s);nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='AuditDataset'];assert len(nodes)==1
 def part(p,i):
  a,b=z[p+'_offsets'][i:i+2];return z[p+'_keys'][a:b],z[p+'_design'][a:b]
 def inject(eeg,row,p,i):
  if rho=='0':return eeg
  k,D=part(p,i);return (eeg+amp*m.component(row,k,D,z['Q'],z['W'])).astype(np.float32)
 for p in P:
  ids,mp=donors[p];assert np.array_equal(ids,z[p+'_eligible']) and np.array_equal([mp[i] for i in ids],z[p+'_donors'])
 # Eye normalization is called by the original class even in EEG modes. Extract original fit_stats.
 fit=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fit_stats'];assert len(fit)==1
 ns={'np':np,'torch':torch,'Dataset':Dataset,'data':data,'donors':donors,'normalize':norm,'em':mu,'es':sd,'inject':inject,'args':SimpleNamespace(mode=mode,seed=42),'SLOTS':max(r['length'] for rows in data.values() for r in rows),'DIM':2524}
 exec(compile(ast.Module(body=fit,type_ignores=[]),str(SRC),'exec'),ns);ns['gm'],ns['gs']=ns['fit_stats']('eye',4)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SRC),'exec'),ns);DS=ns['AuditDataset'];device=torch.device('cuda:0');torch.backends.cuda.matmul.allow_tf32=False
 X={};M={};T={};S={};word={}
 for p in P:
  xs=[];ms=[];ts=[];ss=[];wx=[];wy=[];wg=[];wt=[]
  ids=donors[p][0];offset=0
  for x,mask,t,sub in DataLoader(DS(p),batch_size=16,shuffle=False,num_workers=0):
   xs.append((x*mask.unsqueeze(-1)).reshape(len(x),-1));ms.append(mask.float());ts.extend(t);ss.extend(sub)
   for j in range(len(x)):
    i=ids[offset+j];row=data[p][i];assert row['text']==t[j] and row['subject']==sub[j];k,D=part(p,i);ok=D[:,0]!=0;n=len(k);assert int(mask[j].sum())==n
    # Target is recipient's actual nuisance-residualized PCA4 key, never donor's target.
    if ok.any():
     wx.append(x[j,:n,:2520][ok].clone());wy.append(k[ok].astype(np.float32));wg.extend([offset+j]*int(ok.sum()));wt.extend(np.array(row['text'].split(),dtype=str)[ok].tolist())
   offset+=len(x)
  X[p]=torch.cat(xs);M[p]=torch.cat(ms);T[p]=ts;S[p]=ss;word[p]=(torch.cat(wx),torch.from_numpy(np.concatenate(wy)),np.array(wg),np.array(wt));del xs,ms,wx,wy
 assert [len(T[p]) for p in P]==[3213,574,602] and len(set(T['test']))==51
 canon=lambda p:{' '.join(t.casefold().split()) for t in T[p]};assert not(canon('train')&canon('val') or canon('train')&canon('test') or canon('val')&canon('test'))
 old=f.read(f.dest(42,rho,mode)/'predictions.csv');assert sorted(zip(S['test'],T['test']))==sorted((r['subject'],r['reference']) for r in old)
 # R9 raw probe, same normalization, dual ridge, TFIDF target, fractional ties and alpha selection.
 vec=TfidfVectorizer(token_pattern=r'(?u)\b\w+\b',min_df=1);vec.fit(sorted(set(T['train'])));y=torch.as_tensor(vec.transform(T['train']).toarray(),dtype=torch.float32,device=device)
 cand={p:sorted(set(T[p])) for p in ('val','test')}; ct={p:torch.as_tensor(vec.transform(cand[p]).toarray(),dtype=torch.float32,device=device) for p in cand};idx={p:np.array([cand[p].index(t) for t in T[p]]) for p in cand}
 x=torch.cat([X['train'].to(device),M['train'].to(device)],1);mean=x.mean(0);x-=mean;G=x@x.T;scale=G.diag().mean().clamp_min(1e-8);G/=scale;K={}
 for p in cand:
  zz=torch.cat([X[p].to(device),M[p].to(device)],1);K[p]=(zz-mean)@x.T/scale;del zz
 def scores(W,p):return torch.nn.functional.normalize(K[p]@W,dim=1)@torch.nn.functional.normalize(ct[p],dim=1).T
 def hit(A,p):
  a=A.detach().cpu().numpy();ties=np.isclose(a,a.max(1)[:,None],atol=1e-7,rtol=0);return ties[np.arange(len(a)),idx[p]]/ties.sum(1)
 best=None;grid=[]
 for alpha in ALPHAS:
  R=G.clone();R.diagonal().add_(alpha);W=torch.linalg.solve(R,y);v=float(hit(scores(W,'val'),'val').mean());grid.append([alpha,v]);del R
  if best is None or v>best[0]:best=(v,alpha,W)
 score=scores(best[2],'test');h=hit(score,'test');o=O/'EA1'/f'rho{rho}_{mode}_seed42';o.mkdir(parents=True,exist_ok=False)
 np.savez_compressed(o/'sentence_probe.npz',subject=np.array(S['test']),reference=np.array(T['test']),candidates=np.array(cand['test']),scores=score.cpu().numpy(),top1=h)
 raw={'alpha':best[1],'val_top1':best[0],'test_top1':float(h.mean()),'n':len(h),'alpha_grid_val':grid};del X,M,x,mean,G,K,best,W,y,score;torch.cuda.empty_cache()
 # Word-level primal ridge, train-only centering/scaling, validation MSE alpha choice.
 xx,yy,_,_=word['train'];xx=xx.to(device);yy=yy.to(device);xm=xx.mean(0);ym=yy.mean(0);xx-=xm;yy-=ym;G=xx.T@xx;scale=G.diag().sum()/len(xx);scale=scale.clamp_min(1e-8);G/=scale;cross=xx.T@yy/scale;vx,vy,_,_=word['val'];vx=vx.to(device)-xm;vy=vy.to(device);best=None;grid=[]
 for alpha in ALPHAS:
  R=G.clone();R.diagonal().add_(alpha);W=torch.linalg.solve(R,cross);loss=float(((vx@W+ym-vy)**2).mean());grid.append([alpha,loss]);del R
  if best is None or loss<best[0]:best=(loss,alpha,W)
 tx,ty,groups,tokens=word['test'];pred=((tx.to(device)-xm)@best[2]+ym).cpu().numpy().astype(np.float64);truth=ty.numpy().astype(np.float64);err=((pred-truth)**2).sum(1);base=((truth-truth.mean(0))**2).sum(1);hits=np.zeros(len(truth));sizes=[]
 for i in np.unique(groups):
  ix=np.flatnonzero(groups==i);sizes.append(len(ix))
  a=pred[ix];b=truth[ix];sim=(a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12))@(b/np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12)).T;ties=np.isclose(sim,sim.max(1)[:,None],atol=1e-7,rtol=0);hits[ix]=np.diag(ties)/ties.sum(1)
 # Exclude singleton sentences from retrieval (R2 includes all active words).
 sizes_per=np.bincount(groups,minlength=len(T['test']));valid=sizes_per[groups]>1
 np.savez_compressed(o/'word_probe.npz',prediction=pred,target=truth,query_index=groups,token=tokens,top1=hits,valid_retrieval=valid,subject=np.array(S['test'])[groups],reference=np.array(T['test'])[groups]);assert base.sum()>0 and valid.any()
 wr={'alpha':best[1],'validation_mse':best[0],'alpha_grid_val':grid,'test_r2':float(1-err.sum()/base.sum()),'test_within_sentence_top1':float(hits[valid].mean()),'chance_mean':float(np.mean(1/sizes_per[groups[valid]])),'n_word':len(truth),'n_retrieval_words':int(valid.sum()),'target':'recipient nuisance-residualized PCA4 key; active known-observed slots only; within-sentence slot candidates (including repeated words); singletons excluded; fractional ties'}
 write(o/'summary.json',{'rho':rho,'mode':mode,'seed':42,'sentence':raw,'word':wr,'input_design_sha256':sha(path/'design.json'),'keys_sha256':d['keys_sha256'],'amplitude':amp,'source_sha256':SH,'wrapper_sha256':sha(__file__)})
 (o/'COMPLETE').write_text('PASS\n');print('EA1 FINISHED',rho,mode,raw,wr,flush=True)

def ea1_aggregate():
 out=O/'EA1';records={};keys=None;A=[];word_rows=[]
 for rho in LOW:
  aa=[];ww=[];records[rho]={}
  for mode in MODES:
   p=out/f'rho{rho}_{mode}_seed42';assert (p/'COMPLETE').is_file();records[rho][mode]=get(p/'summary.json');z=np.load(p/'sentence_probe.npz',allow_pickle=False);k=list(zip(z['subject'],z['reference']));assert len(k)==len(set(k))==602 and len(z['candidates'])==51
   if keys is None:keys=k
   assert k==keys;aa.append(z['top1']);w=np.load(p/'word_probe.npz',allow_pickle=False);g=w['query_index'];target=w['target'];pred=w['prediction'];valid=w['valid_retrieval'];ww.append({'g':g,'target':target,'pred':pred,'valid':valid,'hit':w['top1']})
  A.append(aa);word_rows.append(ww)
 A=np.array(A);su,si=np.unique([k[0] for k in keys],return_inverse=True);st,ti=np.unique([k[1] for k in keys],return_inverse=True);rng=np.random.default_rng(20261214);B=[];BW=[]
 def wordstat(w,wt):
  v=wt[w['g']];t=w['target'];p=w['pred'];tot=v.sum();q=w['valid'];den=(v[q]).sum()
  if tot==0 or den==0:return [np.nan,np.nan]
  tm=(v[:,None]*t).sum(0)/tot;ss=(v*((t-tm)**2).sum(1)).sum();return [1-(v*((t-p)**2).sum(1)).sum()/ss if ss>0 else np.nan,(v[q]*w['hit'][q]).sum()/den]
 for _ in range(5000):
  w=np.bincount(rng.integers(len(su),size=len(su)),minlength=len(su))[si]*np.bincount(rng.integers(len(st),size=len(st)),minlength=len(st))[ti]
  if w.sum():
   B.append((A*w).sum(2)/w.sum());BW.append([[wordstat(v,w) for v in rr] for rr in word_rows])
 B=np.array(B);BW=np.array(BW);assert np.isfinite(BW).all();D=B[:,:,0]-B[:,:,1];DW=BW[:,:,0]-BW[:,:,1];res={}
 for i,r in enumerate(LOW):
  res[r]={'sentence':{m:{'mean':float(A[i,j].mean()),'ci95':np.quantile(B[:,i,j],[.025,.975]).tolist()} for j,m in enumerate(MODES)},'sentence_eeg_minus_shuffle':{'mean':float((A[i,0]-A[i,1]).mean()),'ci95':np.quantile(D[:,i],[.025,.975]).tolist()},'word':{m:{'mean':wordstat(word_rows[i][j],np.ones(602)),'ci95':np.quantile(BW[:,i,j],[.025,.975],axis=0).tolist()} for j,m in enumerate(MODES)},'word_eeg_minus_shuffle':{'mean':(np.array(wordstat(word_rows[i][0],np.ones(602)))-wordstat(word_rows[i][1],np.ones(602))).tolist(),'ci95':np.quantile(DW[:,i],[.025,.975],axis=0).tolist()}}
  res[r]['sentence_ci_nonoverlap_eeg_higher']=bool(res[r]['sentence']['eeg']['ci95'][0]>res[r]['sentence']['shuffle']['ci95'][1])
 write(out/'summary.json',{'seed':42,'metrics_word':['R2','within_sentence_top1'],'bootstrap':'5000 crossed subject/sentence paired resamples, conditional on split and fixed seed; no multiplicity adjustment','results':res,'runs':records});print('EA1 COMPLETE 8/8',flush=True)

def ea2_setup():
 f=load();orig=f.design_path;f.OUT=O/'EA2';f.DOSES=('0',)+HIGH;f.SEEDS=SEEDS;f.design_path=orig # orig refers to global OUT for non42: explicitly fix paths below
 f.design_path=lambda s:f.PILOT/'injection_design_seed42_maskaware_v2' if s==42 else F/'designs'/f'seed{s}'
 return f

def ea2_prepare(seed):
 f=ea2_setup();assert f.design_path(seed).is_dir(),'Missing original design; no refit';f.prepare(seed)

def ea2_run(seed,rho,mode):
 f=ea2_setup();f.run(seed,rho,mode)

def ea2_aggregate():
 f=load();out=O/'EA2';doses=LOW+HIGH;keys=None;A=[];rows=[]
 def f1(p,r):return 2*sum((p&r).values())/max(1,sum(p.values())+sum(r.values()))
 for seed in SEEDS:
  ar=[]
  for rho in doses:
   mm=[];root=F if rho in LOW else out
   for mode in MODES:
    t=root/'runs'/f'rho{rho}_{mode}_seed{seed}';assert (t/'COMPLETE').is_file();p=sorted(f.read(t/'predictions.csv'),key=lambda r:(r['subject'],r['reference']));k=[(r['subject'],r['reference']) for r in p];assert len(k)==len(set(k))==602
    if keys is None:keys=k;refs=sorted({r for s,r in k});assert len(refs)==51;cand=[Counter(r.lower().split()) for r in refs]
    assert k==keys;aa=[]
    for r in p:
     h=Counter(r['prediction'].lower().split());tgt=Counter(r['reference'].lower().split());sc=np.array([f1(h,c) for c in cand]);q=sc[refs.index(r['reference'])];ties=(sc==q).sum();gt=(sc>q).sum();aa.append([sum((h&tgt).values()),sum(h.values()),sum(tgt.values()),f1(h,tgt),float(gt==0)/ties,1+gt+(ties-1)/2])
    a=np.array(aa);met=get(t/'metrics.json');z=a.sum(0);bl=100*z[0]/max(1,z[1])*min(1,np.exp(1-z[2]/max(1,z[1])));assert np.allclose([bl,*a[:,3:].mean(0)],[met['bleu1'],met['token_f1'],met['retrieval_top1'],met['retrieval_mean_rank']],atol=1e-10)
    dd=get(root/'designs'/f'dose{rho}_seed{seed}.json')['diagnostics'] if rho!='0' else None
    rows.append({'seed':seed,'rho':rho,'mode':mode,'source':'original_EA' if rho in LOW else 'EA2','bleu1':met['bleu1'],'token_f1':met['token_f1'],'retrieval_top1':met['retrieval_top1'],'mean_rank':met['retrieval_mean_rank'],'unique_predictions':len({r['prediction'] for r in p}),'val_loss':met['history'][-1]['val_loss'],'actual_train_rho':dd['train'][mode]['component_ratio'] if dd else 0,'actual_test_rho':dd['test'][mode]['component_ratio'] if dd else 0});mm.append(a)
   ar.append(mm)
  A.append(ar)
 A=np.array(A);su,si=np.unique([k[0] for k in keys],return_inverse=True);st,ti=np.unique([k[1] for k in keys],return_inverse=True)
 def metric(a,w):
  z=(a*w[None,None,None,:,None]).sum(3);b=100*z[...,0]/np.maximum(1,z[...,1])*np.minimum(1,np.exp(1-z[...,2]/np.maximum(1,z[...,1])));return np.concatenate([b[...,None],z[...,3:]/w.sum()],axis=-1).mean(0)
 point=metric(A,np.ones(len(keys)));rng=np.random.default_rng(20261214);B=[]
 for _ in range(5000):
  w=np.bincount(rng.integers(len(su),size=len(su)),minlength=len(su))[si]*np.bincount(rng.integers(len(st),size=len(st)),minlength=len(st))[ti]
  if w.sum():B.append(metric(A[rng.integers(len(SEEDS),size=len(SEEDS))],w))
 B=np.array(B);D=B[:,:,0]-B[:,:,1];res={}
 for i,rho in enumerate(doses):
  res[rho]={'conditions':{m:{'mean':point[i,j].tolist(),'ci95':np.quantile(B[:,i,j],[.025,.975],axis=0).tolist()} for j,m in enumerate(MODES)},'eeg_minus_shuffle':{'mean':(point[i,0]-point[i,1]).tolist(),'ci95':np.quantile(D[:,i],[.025,.975],axis=0).tolist()},'incremental_vs_zero':{'mean':(point[i,0]-point[i,1]-point[0,0]+point[0,1]).tolist(),'ci95':np.quantile(D[:,i]-D[:,0],[.025,.975],axis=0).tolist()}}
 with (out/'results.csv').open('w') as fp:w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write(out/'summary.json',{'seeds':SEEDS,'doses':doses,'metrics':['BLEU1','TokenF1','Top1_fraction','MeanRank'],'new_runs':12,'reused_lower_dose_runs':24,'original_five_seed_summary':str(F/'summary.json'),'bootstrap':'5000 crossed paired seeds/subjects/sentences, conditional on split; no multiplicity adjustment; threshold is tested grid, not exact lower bound','results':res,'scientific_validation':'PENDING'});print('EA2 COMPLETE 12/12',flush=True)

def controller(stage):
 g=6 if stage=='EA1' else 7;lk,uuid=lock_gpu(g);f=load();out=O/stage;out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir(exist_ok=True);env={**ENV,'CUDA_VISIBLE_DEVICES':uuid};py=sys.executable
 def sub(args,name,envv=env,exe=py):
  print('RUNNING',stage,name,flush=True)
  with (out/'logs'/f'{name}.log').open('a') as fp:subprocess.run([str(exe),'-u',__file__,*args],env=envv,stdout=fp,stderr=subprocess.STDOUT,check=True)
  print('FINISHED',stage,name,flush=True)
 if stage=='EA1':
  for rho in LOW:
   for mode in MODES:
    p=out/f'rho{rho}_{mode}_seed42';
    if (p/'COMPLETE').is_file():continue
    assert not p.exists(),f'partial output {p}; inspect';sub(['ea1',rho,mode],p.name)
  ea1_aggregate()
 else:
  for seed in SEEDS:
   sub(['prepare',str(seed)],f'prepare_{seed}',{**ENV,'CUDA_VISIBLE_DEVICES':''},_paths.PYTHON)
  for seed in SEEDS:
   for rho in HIGH:
    for mode in MODES:
     p=out/'runs'/f'rho{rho}_{mode}_seed{seed}';
     if (p/'COMPLETE').is_file():continue
     assert not p.exists(),f'partial output {p}; inspect';sub(['ea2',str(seed),rho,mode],p.name)
  ea2_aggregate()
 write(out/'COMPLETE.json',{'stage':stage,'execution_status':'COMPLETE','scientific_validation':'PENDING','next_stage_started':False})
if __name__=='__main__':
 a=sys.argv[1:];cmd=a[0]
 if cmd in ('EA1','EA2'):controller(cmd)
 elif cmd=='ea1':ea1_run(*a[1:])
 elif cmd=='prepare':ea2_prepare(int(a[1]))
 elif cmd=='ea2':ea2_run(int(a[1]),a[2],a[3])
 else:raise ValueError(a)
