import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import os, sys, json, hashlib, importlib.util, csv, shutil, subprocess, fcntl, datetime, math, traceback
from pathlib import Path
from collections import Counter
import numpy as np
H=_paths.WORK; C=H/'stage'; V=H/'followup'; R=V/'EA_followup_1214'
OUT=V/'BART_longsched_Y7'; OLD=R/'EA3_fixed_1215'
S=(42,123,312,2026,3407); E=(2,5,10)
K=('natural_eeg','natural_shuffle','wordkey_eeg','wordkey_shuffle','aligned_eeg','aligned_shuffle','zero_length')
SRC=_paths.code('train_bart_final.py')
ORIG=_paths.code('EA3_fixed_gpu67_1215.py'); EA4=_paths.code('ea4_original.py')
HASH='4e1613f849b489ea207475e61e17b0fd1f653ac0e00e9139a98a88dd20a15f26'; ALIGN_HASH='ac44385a165f9c6aa4f54cfd998b755d01c45eb79490ddbde99a309ba4cda2a7'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,o):
 p=Path(p); t=p.with_suffix('.tmp');t.write_text(json.dumps(o,indent=2,allow_nan=False));t.replace(p)
def load(p,n):
 spec=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def runpath(s,k):return OUT/'runs'/f'{k}_seed{s}'
def reuse(s,k):return s in S[:2] and k in K[:4]
def oldpath(s,k):return OLD/'runs'/f'SB_rho{"0" if k.startswith("natural") else "0.3"}_{k.split("_")[-1]}_seed{s}'
def aligned_design(s):
 return (R/'EA4_aligned_1215' if s in S[:2] else R/'EA_seeds5_1217/aligned30')/'designs'/f'seed{s}'
def check_aligned(s):
 p=aligned_design(s); d=read(p/'design.json')
 assert d['seed']==s and d['rho']==.3 and d['wrapper_sha256']==ALIGN_HASH
 assert all(v['projection_cosine']>=.9 for v in d['alignment'].values())
 assert abs(d['diagnostics']['train']['eeg']['component_ratio']-.3)<5e-5 and d['diagnostics']['train']['eeg']['nuisance_cross_norm']<1e-6
 for q in ('train','val','test'): assert (p/f'{q}_component.npy').is_file(),str(p/f'{q}_component.npy')
 return p,d
def validate(p,s,k):
 d=read(p/'run_report.json')
 assert (p/'COMPLETE').is_file() and d['seed']==s and d['epochs_run']==10 and d['evaluation_epochs']==list(E)
 assert not d['early_stopping'] and not d['validation_checkpoint_selection']
 for e in E:
  q=p/f'epoch{e:02d}';r=read(q/'evaluation_report.json');m=read(q/'metrics.json')
  assert (q/'COMPLETE').is_file() and r['prediction_sha256']==sha(q/'predictions.csv') and r['metrics_sha256']==sha(q/'metrics.json')
  assert m['seed']==s and m['retrieval_candidates']==51 and m['test_samples']==602 and not m['teacher_forcing_eval'] and len(m['history'])==e
 if reuse(s,k):
  assert d['wrapper_sha256']==HASH and d['source_sha256']==sha(SRC) and d['schedule']=='SB' and d['lr']==2e-5 and d['batch_size']==16
  assert d['mode']==k.split('_')[-1] and d['rho']==(0 if k.startswith('natural') else .3)
 return d
def one(s,k):
 import random,torch
 assert sha(ORIG)==HASH and sha(EA4)==ALIGN_HASH
 orig=load(ORIG,'ea3'); a=orig.load();f,m,path,d,z=a.checked(s);m.SEED=s
 t=runpath(s,k);assert not t.exists()
 mode='zero_length' if k=='zero_length' else k.split('_')[-1]
 kind=k.split('_')[0]; amp=0.; diagnostics={}; state={}
 if kind=='aligned':
  p,ad=check_aligned(s)
  assert ad['base_design_sha256']==sha(path/'design.json') and ad['base_keys_sha256']==d['keys_sha256'] and ad['source_sha256']==sha(SRC)
  for q in orig.P:
   fp=p/f'{q}_component.npy';assert sha(fp)==ad['component_sha256'][q]
   state[q]=np.load(fp,mmap_mode='r')
  amp=ad['amplitude'];diagnostics=ad['diagnostics']
 elif kind=='wordkey':
  amp=float(z['amp'])*np.sqrt((.3/.7)/(.01/.99))
 def gate(data,donors,em,es):
  assert np.array_equal(em,z['mu']) and np.array_equal(es,z['sd'])
  for q in orig.P:
   ids,mp=donors[q];assert np.array_equal(ids,z[q+'_eligible']) and np.array_equal([mp[i] for i in ids],z[q+'_donors'])
  if kind=='wordkey':
   mu,sd,norm=m.exact_normalizer(data);assert np.array_equal(mu,em) and np.array_equal(sd,es)
   for q in orig.P:
    off=z[q+'_offsets']; keys=[z[q+'_keys'][i:j] for i,j in zip(off[:-1],off[1:])]; D=[z[q+'_design'][i:j] for i,j in zip(off[:-1],off[1:])]
    ids,mp=donors[q];diagnostics[q]={v:m.moments(data[q],keys,used,z['Q'],mu,sd,norm,amp,D,z['W']) for v,used in [('eeg',ids),('shuffle',[mp[i] for i in ids])]}
   tr=diagnostics['train']['eeg'];assert abs(tr['component_ratio']-.3)<5e-5 and tr['nuisance_cross_norm']<1e-6
 def prepare_oracle(model):
  if kind=='aligned':
   w=model.projection.weight.detach().cpu().numpy()[:,:2520].copy();emb=model.bart.get_input_embeddings().weight.detach().cpu().numpy()
   assert hashlib.sha256(w.tobytes()).hexdigest()==ad['projection_sha256']
   assert hashlib.sha256(emb.tobytes()).hexdigest()==ad['embedding_sha256']
 def inject(eeg,row,q,idx):
  if kind not in ('wordkey','aligned'):return eeg
  i,j=z[q+'_offsets'][idx:idx+2]
  comp=state[q][i:j].astype(np.float64) if kind=='aligned' else m.component(row,z[q+'_keys'][i:j],z[q+'_design'][i:j],z['Q'],z['W'])
  assert comp.shape==eeg.shape
  return (eeg+amp*comp).astype(np.float32)
 ref=f.read(V/'EA_full_1214/runs'/f'rho0_eeg_seed{s}'/'predictions.csv')
 qkeys=[(r['subject'],r['reference']) for r in ref]; assert len(qkeys)==len(set(qkeys))==602 and len({r for _,r in qkeys})==51
 train,ev=orig.inject_source(SRC.read_text(),t,E)
 anchor='model = AuditModel().to(device)';assert train.count(anchor)==1
 train=train.replace(anchor,anchor+'\nprepare_oracle(model)')
 evcode=compile(ev,str(SRC)+'#evaluation','exec');records=[]
 def evaluate_epoch(ns,e,out):
  rs=random.getstate();nr=np.random.get_state();cr=torch.get_rng_state();gr=torch.cuda.get_rng_state_all();was=ns['model'].training
  eo=out/f'epoch{e:02d}';eo.mkdir(exist_ok=False)
  try:
   local=dict(ns);local['out']=eo;exec(evcode,local)
  finally:
   random.setstate(rs);np.random.set_state(nr);torch.set_rng_state(cr);torch.cuda.set_rng_state_all(gr);ns['model'].train(was)
  met=read(eo/'metrics.json');rows=f.read(eo/'predictions.csv')
  assert [(r['subject'],r['reference']) for r in rows]==qkeys and met['retrieval_candidates']==51 and len(met['history'])==e
  met.update(max_epochs=10,epochs=e,evaluation_epoch=e,unique_predictions=len({r['prediction'] for r in rows}),val_loss=met['history'][-1]['val_loss']);write(eo/'metrics.json',met)
  rep=dict(evaluation_epoch=e,prediction_sha256=sha(eo/'predictions.csv'),metrics_sha256=sha(eo/'metrics.json'));write(eo/'evaluation_report.json',rep);records.append(rep);(eo/'COMPLETE').write_text('PASS\n');print('EVAL COMPLETE',s,k,e,flush=True)
 sys.argv=[str(SRC),'--mode',mode,'--seed',str(s),'--epochs','10','--batch-size','16','--lr','2e-5','--tag','Y7']
 ns=dict(__file__=str(SRC),__name__='__main__',gate=gate,inject=inject,prepare_oracle=prepare_oracle,evaluate_epoch=evaluate_epoch)
 exec(compile(train,str(SRC),'exec'),ns)
 assert len(ns['history'])==10 and len(records)==3
 assert all(math.isfinite(r['val_loss']) and math.isfinite(r['train_loss']) for r in ns['history'])
 write(t/'history.json',ns['history']);write(t/'run_report.json',dict(seed=s,condition=k,mode=mode,epochs_run=10,evaluation_epochs=list(E),early_stopping=False,validation_checkpoint_selection=False,lr=2e-5,batch_size=16,source_sha256=sha(SRC),original_schedule_wrapper_sha256=HASH,patched_training_sha256=hashlib.sha256(train.encode()).hexdigest(),base_design_sha256=sha(path/'design.json'),amplitude=amp,diagnostics=diagnostics,evaluations=records))
 (t/'COMPLETE').write_text('PASS\n')
def aggregate():
 import pandas as pd
 from scipy.stats import t as student_t
 A=[];keys=None;rows=[]
 def f1(x,y):return 2*sum((x&y).values())/max(1,sum(x.values())+sum(y.values()))
 for s in S:
  ss=[]
  for k in K:
   p=oldpath(s,k) if reuse(s,k) else runpath(s,k);rep=validate(p,s,k);ee=[]
   for e in E:
    q=p/f'epoch{e:02d}';m=read(q/'metrics.json');df=pd.read_csv(q/'predictions.csv',keep_default_na=False).sort_values(['subject','reference']);kk=list(zip(df.subject,df.reference))
    if keys is None:keys=kk;refs=sorted(set(df.reference));cand=[Counter(v.lower().split()) for v in refs]
    assert kk==keys and len(keys)==602 and len(refs)==51
    rr=[]
    for ref,pred in zip(df.reference,df.prediction):
     x=Counter(pred.lower().split());y=Counter(ref.lower().split());sc=np.array([f1(x,c) for c in cand]);v=sc[refs.index(ref)];ties=(sc==v).sum();gt=(sc>v).sum()
     rr.append([sum((x&y).values()),sum(x.values()),sum(y.values()),f1(x,y),float(gt==0)/ties,-(1+gt+(ties-1)/2)])
    a=np.array(rr);zz=a.sum(0);bleu=100*zz[0]/max(1,zz[1])*min(1,np.exp(1-zz[2]/max(1,zz[1])));assert np.allclose([bleu,*a[:,3:5].mean(0),-a[:,5].mean()],[m[x] for x in ('bleu1','token_f1','retrieval_top1','retrieval_mean_rank')])
    diag=rep.get('diagnostics',{}); mode=k.split('_')[-1]
    rows.append(dict(seed=s,condition=k,epoch=e,reused=reuse(s,k),bleu1=bleu,token_f1=m['token_f1'],top1=m['retrieval_top1'],mean_rank=m['retrieval_mean_rank'],unique_predictions=df.prediction.nunique(),val_loss=m['history'][-1]['val_loss'],actual_train_rho=rep.get('actual_train_rho',diag.get('train',{}).get(mode,{}).get('component_ratio',0)),actual_test_rho=rep.get('actual_test_rho',diag.get('test',{}).get(mode,{}).get('component_ratio',0))))
    ee.append(a)
   ss.append(ee)
  A.append(ss)
 A=np.array(A);assert A.shape==(5,7,3,602,6)
 su,si=np.unique([x[0] for x in keys],return_inverse=True);st,ti=np.unique([x[1] for x in keys],return_inverse=True)
 def met(a,w):
  z=(a*w[None,None,None,:,None]).sum(3);b=100*z[...,0]/np.maximum(1,z[...,1])*np.minimum(1,np.exp(1-z[...,2]/np.maximum(1,z[...,1])));return np.concatenate([b[...,None],z[...,3:]/w.sum()],axis=-1)
 seed=met(A,np.ones(len(keys)));point=seed.mean(0);rng=np.random.default_rng(20261215);boot=[]
 while len(boot)<5000:
  w=np.bincount(rng.integers(len(su),size=len(su)),minlength=len(su))[si]*np.bincount(rng.integers(len(st),size=len(st)),minlength=len(st))[ti]
  if w.sum():boot.append(met(A[rng.integers(5,size=5)],w).mean(0))
 B=np.stack(boot);out=[]
 def add(name,point,boot,seed):
  for j,e in enumerate(E):
   for i,m in enumerate(('BLEU1','TokenF1','Top1_fraction','NegativeMeanRank')):
    lo,hi=np.quantile(boot[:,j,i],[.025,.975]);v=seed[:,j,i];h=student_t.ppf(.975,4)*np.std(v,ddof=1)/np.sqrt(5)
    out.append(dict(comparison=name,epoch=e,metric=m,mean=point[j,i],ci_low=lo,ci_high=hi,seed_ci_low=v.mean()-h,seed_ci_high=v.mean()+h,seed_values=json.dumps(v.tolist())))
 for i,k in enumerate(K):add(k,point[i],B[:,i],seed[:,i])
 for i,j in [(0,1),(2,3),(4,5),(0,6)]:
  add(K[i]+'-'+K[j],point[i]-point[j],B[:,i]-B[:,j],seed[:,i]-seed[:,j])
 add('wordkey_gap_minus_natural_gap',point[2]-point[3]-point[0]+point[1],B[:,2]-B[:,3]-B[:,0]+B[:,1],seed[:,2]-seed[:,3]-seed[:,0]+seed[:,1])
 pd.DataFrame(rows).to_csv(OUT/'results.csv',index=False);pd.DataFrame(out).to_csv(OUT/'contrasts.csv',index=False)
 write(OUT/'COMPLETE.json',dict(execution_status='COMPLETE',runs=35,reused=8,new=27,scientific_validation='PENDING'))
def main(gpu):
 assert gpu in (0,1); assert sha(ORIG)==HASH and sha(EA4)==ALIGN_HASH
 assert not OUT.exists(),OUT
 assert not (H/'Y7_results.zip').exists()
 assert shutil.disk_usage(H).free>=10*1024**3
 for s in S:check_aligned(s)
 lk=(H/f'.acl_followup_gpu_{gpu}.lock').open('a+');fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
 used,uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used,uuid','--format=csv,noheader,nounits'],text=True).strip().split(',')
 assert int(used)<=200,('GPU busy',gpu,used)
 OUT.mkdir();(OUT/'runs').mkdir();(OUT/'logs').mkdir()
 shutil.copy2(__file__,OUT/'y7.py')
 write(OUT/'design.json',dict(post_hoc=True,created=datetime.datetime.now().astimezone().isoformat(),seeds=S,conditions=K,epochs=10,eval_epochs=E,lr=2e-5,batch=16,early_stopping=False,selection=False,reuse='original SB seed42/123 natural and wordkey only; hash verified',aligned='reuse original exact components and amplitude; verify initial projection and embeddings',wordkey='original fixed 1% design scaled to 30% with train gate',bootstrap=5000,seed_ci='paired t df4',direction='mean rank negated for positive improvement',source_sha256=sha(SRC),wrapper_sha256=sha(__file__),schedule_wrapper_sha256=HASH,primary='natural EEG minus shuffle; positive retrieval and negative rank CI lower >0',gpu=gpu))
 for s in S:
  for k in K:
   if reuse(s,k):validate(oldpath(s,k),s,k);print('REUSED',s,k,flush=True)
 # Preserve all archived data. Do not create large component arrays.
 errors=[]
 for s in (312,2026,3407,42,123):
  for k in K:
   if reuse(s,k):continue
   print('RUNNING',s,k,flush=True)
   try:
    assert shutil.disk_usage(H).free>=10*1024**3
    env={**os.environ,'CUDA_VISIBLE_DEVICES':uuid.strip(),'CUDA_DEVICE_ORDER':'PCI_BUS_ID','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4'}
    with (OUT/'logs'/f'{k}_seed{s}.log').open('x') as log:subprocess.run([sys.executable,'-u',__file__,'one',str(s),k],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    validate(runpath(s,k),s,k);print('FINISHED',s,k,flush=True)
   except Exception as ex:
    errors.append(dict(seed=s,condition=k,error=repr(ex)));write(OUT/'failures.json',errors);traceback.print_exc()
    if shutil.disk_usage(H).free<10*1024**3:break
  if shutil.disk_usage(H).free<10*1024**3:break
 if errors:raise RuntimeError(errors)
 aggregate()
 import zipfile
 with zipfile.ZipFile(H/'Y7_results.zip','x',zipfile.ZIP_DEFLATED) as z:
  for p in OUT.rglob('*'):
   if p.is_file():z.write(p,p.relative_to(OUT))
  for s in S[:2]:
   for k in K[:4]:
    p=oldpath(s,k)
    for v in p.rglob('*'):
     if v.is_file() and v.suffix in ('.csv','.json'):z.write(v,Path('reused')/p.name/v.relative_to(p))
 print('FINISHED ALL Y7',flush=True)
if __name__=='__main__':
 if sys.argv[1]=='one':one(int(sys.argv[2]),sys.argv[3])
 else:main(int(sys.argv[1]))
