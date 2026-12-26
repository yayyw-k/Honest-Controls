import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import csv, hashlib, importlib.util, json, math, os, subprocess, sys, threading, traceback
from collections import Counter
from pathlib import Path
import numpy as np
H=_paths.WORK; C=H/'stage'; V=H/'followup'; F=V/'EA_full_1214'; R=V/'EA_followup_1214'; O=R/'EA3_fixed_1215'; SRC=_paths.code('train_bart_final.py')
PREV=_paths.code('EA_followup_1214_gpu67.py'); PREV_HASH='eb6089cd69762d7fb212ff4aa864ebc3a82cc967fbaac3f37e0d8b18743059e9'; SOURCE_HASH='3099f2d2c37cb58e074158b18cb35420a06cde91459860368af4a66bc0a9ab74'
SEEDS=(42,123); DOSES=('0','0.3'); MODES=('eeg','shuffle'); SCHEDULES={'SA':('1e-4',5,(1,3,5)), 'SB':('2e-5',10,(2,5,10))}; P=('train','val','test')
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
 assert sha(PREV)==PREV_HASH and sha(SRC)==SOURCE_HASH,'Reviewed source hash mismatch; stop'
 spec=importlib.util.spec_from_file_location('ea_followup_reviewed',PREV);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
 for st,n in [('EA1',8),('EA2',12)]:
  assert get(R/st/'COMPLETE.json')['execution_status']=='COMPLETE'
  rr=R/st if st=='EA1' else R/st/'runs';assert len(list(rr.glob('*/COMPLETE')))==n
 a.load();return a

def previous(rho,seed,mode):return (F if rho=='0' else R/'EA2')/'runs'/f'rho{rho}_{mode}_seed{seed}'
def dosefile(rho,seed):return R/'EA2'/'designs'/f'dose{rho}_seed{seed}.json'
def dest(s,rho,seed,mode):return O/'runs'/f'{s}_rho{rho}_{mode}_seed{seed}'
def inject_source(s,target,eval_epochs):
 edits=[('class AuditDataset(Dataset):','gate(data, donors, em, es)\n\nclass AuditDataset(Dataset):'),('eeg = normalize(r["eeg"], em, es)','eeg = inject(normalize(r["eeg"], em, es), r, self.phase, i)'),('eeg = normalize(donor["eeg"], em, es)','eeg = inject(normalize(donor["eeg"], em, es), donor, self.phase, self.mapping[i])'),('out = ROOT / "results" / args.tag / f"{args.mode}_seed{args.seed}"',f'out = Path({str(target)!r})')]
 for a,b in edits:
  assert s.count(a)==1,('source patch mismatch',a);s=s.replace(a,b)
 mark='# Free generation: no target tokens passed to decoder.';assert s.count(mark)==1
 train,ev=s.split(mark);ev=mark+ev
 # Use original generation and scoring body verbatim at each specified epoch.
 # exec in isolated namespace avoids modifying the training globals.
 anchor='    print(row, flush=True)\n';assert train.count(anchor)==1
 train=train.replace(anchor,anchor+f'    if ep in {tuple(eval_epochs)!r}:\n        evaluate_epoch(globals(), ep, out)\n')
 return train,ev

def run(schedule,rho,seed,mode):
 import random,torch
 assert schedule in SCHEDULES and rho in DOSES and seed in SEEDS and mode in MODES
 a=load();f,m,path,d,z=a.checked(seed);m.SEED=seed
 dp=dosefile(rho,seed) if rho!='0' else None;dd=get(dp) if dp else None
 if dd:
  assert dd['rho']==float(rho) and dd['seed']==seed and dd['base_design_sha256']==sha(path/'design.json') and dd['keys_sha256']==d['keys_sha256'] and dd['wrapper_sha256']==a.HASH
  tr=dd['diagnostics']['train']['eeg'];assert abs(tr['component_ratio']-float(rho))<5e-5 and tr['nuisance_cross_norm']<1e-6
  amp=float(dd['amplitude']);assert np.isclose(amp,float(z['amp'])*np.sqrt((float(rho)/(1-float(rho)))/(.01/.99)),rtol=1e-12,atol=1e-12)
 else:amp=0.
 old=previous(rho,seed,mode);assert (old/'COMPLETE').is_file();oldreport=get(old/'run_report.json');assert oldreport['prediction_sha256']==sha(old/'predictions.csv') and oldreport['dose_design_sha256']==(sha(dp) if dp else None)
 if rho=='0':assert oldreport['legacy_byte_identical'] is True
 ref=f.read(old/'predictions.csv');q=[(r['subject'],r['reference']) for r in ref];assert len(q)==len(set(q))==602 and len({r for _,r in q})==51
 t=dest(schedule,rho,seed,mode);assert not t.exists(),('partial output',str(t));lr,epochs,eval_epochs=SCHEDULES[schedule]
 def inject(eeg,row,phase,index):
  if rho=='0':return eeg
  off=z[phase+'_offsets'];i,j=off[index:index+2];key=z[phase+'_keys'][i:j];D=z[phase+'_design'][i:j];assert len(key)==len(eeg)
  return (eeg+amp*m.component(row,key,D,z['Q'],z['W'])).astype(np.float32)
 def gate(data,donors,em,es):
  assert np.array_equal(em,z['mu']) and np.array_equal(es,z['sd'])
  for p in P:
   ids,mp=donors[p];assert np.array_equal(ids,z[p+'_eligible']) and np.array_equal([mp[i] for i in ids],z[p+'_donors'])
 train,ev=inject_source(SRC.read_text(),t,eval_epochs);evcode=compile(ev,str(SRC)+'#evaluation','exec');records=[]
 def evaluate_epoch(ns,ep,out):
  # Original evaluation runs on current model; no selection, updates or early stopping.
  # Save/restore RNG including DataLoader's CPU seed consumption.
  rs=random.getstate();nr=np.random.get_state();cr=torch.get_rng_state();gr=torch.cuda.get_rng_state_all();was=ns['model'].training
  eo=out/f'epoch{ep:02d}';eo.mkdir(exist_ok=False)
  try:
   e=dict(ns);e['out']=eo;exec(evcode,e)
  finally:
   random.setstate(rs);np.random.set_state(nr);torch.set_rng_state(cr);torch.cuda.set_rng_state_all(gr);ns['model'].train(was)
  met=get(eo/'metrics.json');rows=f.read(eo/'predictions.csv');assert [(r['subject'],r['reference']) for r in rows]==q
  assert met['retrieval_candidates']==51 and met['test_samples']==602 and not met['teacher_forcing_eval'] and met['seed']==seed and met['mode']==mode and len(met['history'])==ep
  met['max_epochs']=epochs;met['epochs']=ep;met['evaluation_epoch']=ep;met['unique_predictions']=len({r['prediction'] for r in rows});met['val_loss']=met['history'][-1]['val_loss'];write(eo/'metrics.json',met)
  rec={'evaluation_epoch':ep,'prediction_sha256':sha(eo/'predictions.csv'),'metrics_sha256':sha(eo/'metrics.json')};write(eo/'evaluation_report.json',rec);records.append(rec);(eo/'COMPLETE').write_text('PASS\n');print('EVAL COMPLETE',schedule,rho,mode,seed,ep,flush=True)
 sys.argv=[str(SRC),'--mode',mode,'--seed',str(seed),'--epochs',str(epochs),'--batch-size','16','--lr',lr,'--tag','EA3_fixed']
 ns={'__file__':str(SRC),'__name__':'__main__','inject':inject,'gate':gate,'evaluate_epoch':evaluate_epoch};exec(compile(train,str(SRC),'exec'),ns)
 hist=ns['history'];assert len(hist)==epochs and [r['epoch'] for r in hist]==list(range(1,epochs+1)) and all(math.isfinite(r['val_loss']) and math.isfinite(r['train_loss']) for r in hist);assert [r['evaluation_epoch'] for r in records]==list(eval_epochs)
 write(t/'history.json',hist);write(t/'run_report.json',{'seed':seed,'rho':float(rho),'mode':mode,'schedule':schedule,'lr':float(lr),'batch_size':16,'epochs_run':epochs,'evaluation_epochs':list(eval_epochs),'early_stopping':False,'validation_checkpoint_selection':False,'source_sha256':SOURCE_HASH,'patched_training_sha256':hashlib.sha256(train.encode()).hexdigest(),'evaluation_source_sha256':hashlib.sha256(ev.encode()).hexdigest(),'wrapper_sha256':sha(__file__),'base_design_sha256':sha(path/'design.json'),'dose_design_sha256':sha(dp) if dp else None,'keys_sha256':d['keys_sha256'],'baseline_prediction_sha256':sha(old/'predictions.csv'),'actual_train_rho':dd['diagnostics']['train'][mode]['component_ratio'] if dd else 0,'actual_test_rho':dd['diagnostics']['test'][mode]['component_ratio'] if dd else 0,'evaluations':records});(t/'COMPLETE').write_text('PASS\n')

def aggregate():
 a=load();f=a.load();keys=None;rows=[];A=[];views=[('original',1)]+[(s,ep) for s,(_,_,es) in SCHEDULES.items() for ep in es]
 def f1(p,r):return 2*sum((p&r).values())/max(1,sum(p.values())+sum(r.values()))
 for seed in SEEDS:
  ss=[]
  for rho in DOSES:
   dd=[]
   for s,ep in views:
    mm=[]
    for mode in MODES:
     if s=='original':
      t=previous(rho,seed,mode);rep=get(t/'run_report.json');assert rep['prediction_sha256']==sha(t/'predictions.csv');di=get(dosefile(rho,seed))['diagnostics'] if rho!='0' else None;tr=di['train'][mode]['component_ratio'] if di else 0;te=di['test'][mode]['component_ratio'] if di else 0
     else:
      parent=dest(s,rho,seed,mode);assert (parent/'COMPLETE').is_file();rep=get(parent/'run_report.json');assert rep['epochs_run']==SCHEDULES[s][1];t=parent/f'epoch{ep:02d}';e=get(t/'evaluation_report.json');assert e['prediction_sha256']==sha(t/'predictions.csv') and e['metrics_sha256']==sha(t/'metrics.json');tr=rep['actual_train_rho'];te=rep['actual_test_rho']
     assert (t/'COMPLETE').is_file();p=sorted(f.read(t/'predictions.csv'),key=lambda r:(r['subject'],r['reference']));k=[(r['subject'],r['reference']) for r in p];assert len(k)==len(set(k))==602
     if keys is None:keys=k;refs=sorted({r for _,r in k});assert len(refs)==51;cand=[Counter(r.lower().split()) for r in refs]
     assert k==keys;aa=[]
     for r in p:
      h=Counter(r['prediction'].lower().split());q=Counter(r['reference'].lower().split());sc=np.array([f1(h,c) for c in cand]);v=sc[refs.index(r['reference'])];ties=(sc==v).sum();gt=(sc>v).sum();aa.append([sum((h&q).values()),sum(h.values()),sum(q.values()),f1(h,q),float(gt==0)/ties,1+gt+(ties-1)/2])
     x=np.array(aa);met=get(t/'metrics.json');z=x.sum(0);bl=100*z[0]/max(1,z[1])*min(1,np.exp(1-z[2]/max(1,z[1])));assert np.allclose([bl,*x[:,3:].mean(0)],[met['bleu1'],met['token_f1'],met['retrieval_top1'],met['retrieval_mean_rank']],atol=1e-10)
     rows.append({'seed':seed,'rho':rho,'schedule':s,'epoch':ep,'mode':mode,'bleu1':met['bleu1'],'token_f1':met['token_f1'],'retrieval_top1':met['retrieval_top1'],'mean_rank':met['retrieval_mean_rank'],'unique_predictions':len({r['prediction'] for r in p}),'val_loss':met['history'][-1]['val_loss'],'actual_train_rho':tr,'actual_test_rho':te});mm.append(x)
    dd.append(mm)
   ss.append(dd)
  A.append(ss)
 A=np.array(A);assert A.shape==(2,2,7,2,602,6);su,si=np.unique([k[0] for k in keys],return_inverse=True);st,ti=np.unique([k[1] for k in keys],return_inverse=True)
 def metric(a,w):
  z=(a*w[None,None,None,None,:,None]).sum(4);b=100*z[...,0]/np.maximum(1,z[...,1])*np.minimum(1,np.exp(1-z[...,2]/np.maximum(1,z[...,1])));return np.concatenate([b[...,None],z[...,3:]/w.sum()],axis=-1).mean(0)
 point=metric(A,np.ones(len(keys)));rng=np.random.default_rng(20261215);B=[]
 for _ in range(5000):
  w=np.bincount(rng.integers(len(su),size=len(su)),minlength=len(su))[si]*np.bincount(rng.integers(len(st),size=len(st)),minlength=len(st))[ti]
  if w.sum():B.append(metric(A[rng.integers(len(SEEDS),size=len(SEEDS))],w))
 B=np.stack(B);D=B[...,0,:]-B[...,1,:];G=point[...,0,:]-point[...,1,:];res={}
 def stat(x,b):return {'mean':x.tolist(),'ci95':np.quantile(b,[.025,.975],axis=0).tolist()}
 for j,(s,ep) in enumerate(views):
  v={}
  for i,rho in enumerate(DOSES):
   v[rho]={'conditions':{m:stat(point[i,j,k],B[:,i,j,k]) for k,m in enumerate(MODES)},'eeg_minus_shuffle':stat(G[i,j],D[:,i,j]),'gap_change_vs_original_schedule':stat(G[i,j]-G[i,0],D[:,i,j]-D[:,i,0])}
  v['dose_specific_gap_30_minus_0']=stat(G[1,j]-G[0,j],D[:,1,j]-D[:,0,j]);res[f'{s}_epoch{ep}']=v
 with (O/'results.csv').open('w') as fp:w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write(O/'summary.json',{'seeds':SEEDS,'doses':DOSES,'views':views,'metrics':['BLEU1','TokenF1','Top1_fraction','MeanRank'],'new_runs':16,'new_epoch_evaluations':48,'baseline_runs':8,'bootstrap':'5000 crossed paired seeds/subjects/sentences conditional on split; unadjusted exploratory CIs, only two seeds; no equivalence claim; compare 30%-0% gap as well as absolute gap','results':res,'scientific_validation':'PENDING','next_stage_started':False});write(O/'COMPLETE.json',{'execution_status':'COMPLETE','runs':16,'epoch_evaluations':48,'scientific_validation':'PENDING','next_stage_started':False});print('EA3 FIXED COMPLETE 16/16; 48/48 EVALUATIONS',flush=True)

def controller():
 a=load();locks=[];uuids={}
 for g in (6,7):
  lk,u=a.lock_gpu(g);locks.append(lk);uuids[g]=u
 assert not O.exists(),f'Existing output {O}; inspect, do not overwrite'
 for s,(_,_,es) in SCHEDULES.items():
  train,ev=inject_source(SRC.read_text(),O/'patch_check',es);compile(train,str(SRC),'exec');compile(ev,str(SRC),'exec')
 O.mkdir(parents=True);(O/'logs').mkdir();write(O/'execution_design.json',{'seeds':SEEDS,'doses':DOSES,'modes':MODES,'gpus':{'6':'SA','7':'SB'},'schedules':SCHEDULES,'early_stopping':False,'validation_checkpoint_selection':False,'evaluation_rng_restored':True,'source_sha256':sha(SRC),'prior_wrapper_sha256':sha(PREV),'wrapper_sha256':sha(__file__),'no_new_injection_fit':True,'no_automatic_followup':True,'new_runs':16,'new_epoch_evaluations':48,'supersedes':'EA3 3/30%, seeds 42/123/312, early stopping; preserved in separate directory if executed'})
 errors={};mutex=threading.Lock()
 def worker(g,s):
  try:
   for seed in SEEDS:
    for rho in DOSES:
     for mode in MODES:
      t=dest(s,rho,seed,mode);print('RUNNING',g,t.name,flush=True)
      with (O/'logs'/f'{t.name}.log').open('x') as fp:subprocess.run([sys.executable,'-u',__file__,'run',s,rho,str(seed),mode],env={**ENV,'CUDA_VISIBLE_DEVICES':uuids[g]},stdout=fp,stderr=subprocess.STDOUT,check=True)
      assert (t/'COMPLETE').is_file();print('FINISHED',g,t.name,flush=True)
  except Exception as e:
   with mutex:errors[str(g)]=repr(e);write(O/'gate_failures.json',errors)
   traceback.print_exc()
 threads=[threading.Thread(target=worker,args=(g,s)) for g,s in [(6,'SA'),(7,'SB')]]
 for t in threads:t.start()
 for t in threads:t.join()
 assert not errors,errors;assert len(list((O/'runs').glob('*/COMPLETE')))==16 and len(list((O/'runs').glob('*/epoch*/COMPLETE')))==48;aggregate()
if __name__=='__main__':
 if len(sys.argv)==1:controller()
 elif sys.argv[1]=='run':run(sys.argv[2],sys.argv[3],int(sys.argv[4]),sys.argv[5])
 else:raise ValueError(sys.argv)

