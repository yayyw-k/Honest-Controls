import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import csv, fcntl, hashlib, importlib.util, json, os, shutil, subprocess, sys, threading, traceback
from collections import Counter
from pathlib import Path
import numpy as np
H=_paths.WORK; CTRL=H/'stage'; V5=H/'followup'; PILOT=V5/'EA_pilot_1214'; OUT=V5/'EA_full_1214'; ROOT=H/'bart_adapter'; SRC=_paths.code('train_bart_final.py')
BASE=_paths.code('EA_pilot_1pct_maskaware_v2.py'); BASE_HASH='fb8d656f660fccc56163ea3dd15afb500b3cf34e92feb380b73b8531b5e10167'
SEEDS=(42,123,312,2026,3407); DOSES=('0','0.003','0.01','0.03'); MODES=('eeg','shuffle'); PHASES=('train','val','test'); GPUS=(2,3)
ENV={**os.environ,'CUDA_DEVICE_ORDER':'PCI_BUS_ID','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4'}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def write(p,d):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2,allow_nan=False)); t.replace(p)
def read(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def mod():
 assert sha(BASE)==BASE_HASH,'Pilot source hash mismatch'
 spec=importlib.util.spec_from_file_location('pilot',BASE); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def design_path(seed):return PILOT/'injection_design_seed42_maskaware_v2' if seed==42 else OUT/'designs'/f'seed{seed}'
def dest(seed,rho,mode):return OUT/'runs'/f'rho{rho}_{mode}_seed{seed}'
def pilot_gate():
 m=mod();m.legacy_gate(); p=json.loads((PILOT/'pilot_summary.json').read_text());assert set(p['results'])=={'0','0.01'} and not p['full_40_runs_started']
 d=json.loads((design_path(42)/'design.json').read_text());assert d['wrapper_sha256']==BASE_HASH and d['source_sha256']==sha(SRC) and d['keys_sha256']==sha(design_path(42)/'keys.npz')
 assert abs(d['diagnostics']['train']['eeg']['component_ratio']-.01)<5e-5 and d['diagnostics']['train']['eeg']['nuisance_cross_norm']<1e-6
 for phase in PHASES:assert d['data_sha256'][phase]==sha(ROOT/'data_v2'/f'{phase}.pkl')
 for rho in ('0','0.01'):
  for mode in MODES:
   old=PILOT/f'rho{rho}_{mode}_seed42';assert (old/'COMPLETE').is_file();assert len(read(old/'predictions.csv'))==602
   if rho=='0.01':
    r=json.loads((old/'pilot_report.json').read_text());assert r['design_sha256']==sha(design_path(42)/'design.json') and r['keys_sha256']==d['keys_sha256'] and r['query_match']
 return d

def prepare(seed):
 m=mod(); m.SEED=seed;m.RHO=.01;m.PRE=design_path(seed)
 if not m.PRE.exists():m.prepare()
 d=json.loads((m.PRE/'design.json').read_text());assert d['seed']==seed and d['rho']==.01 and d['wrapper_sha256']==BASE_HASH and d['source_sha256']==sha(SRC) and d['keys_sha256']==sha(m.PRE/'keys.npz')
 for p in PHASES:assert d['data_sha256'][p]==sha(ROOT/'data_v2'/f'{p}.pkl')
 z=dict(np.load(m.PRE/'keys.npz',allow_pickle=False));data,donors=m.load_data();mu,sd,norm=m.exact_normalizer(data)
 assert np.array_equal(mu,z['mu']) and np.array_equal(sd,z['sd'])
 keys={};D={}
 for p in PHASES:
  ids,mp=donors[p]; assert np.array_equal(ids,z[p+'_eligible']) and np.array_equal([mp[i] for i in ids],z[p+'_donors']); off=z[p+'_offsets'];keys[p]=[z[p+'_keys'][a:b] for a,b in zip(off[:-1],off[1:])];D[p]=[z[p+'_design'][a:b] for a,b in zip(off[:-1],off[1:])]
 for rho in DOSES[1:]:
  amp=float(z['amp'])*np.sqrt((float(rho)/(1-float(rho)))/(.01/.99)); report={}
  for p in PHASES:
   ids,mp=donors[p];report[p]={}
   for mode,used in [('eeg',ids),('shuffle',[mp[i] for i in ids])]:report[p][mode]=m.moments(data[p],keys[p],used,z['Q'],mu,sd,norm,amp,D[p],z['W'])
  tr=report['train']['eeg'];assert abs(tr['component_ratio']-float(rho))<5e-5 and tr['nuisance_cross_norm']<1e-6,tr
  write(OUT/'designs'/f'dose{rho}_seed{seed}.json',{'rho':float(rho),'seed':seed,'amplitude':amp,'base_design_sha256':sha(m.PRE/'design.json'),'keys_sha256':sha(m.PRE/'keys.npz'),'diagnostics':report,'coverage':d['coverage'],'same_word_fraction_after_shuffle':{p:d['diagnostics'][p]['same_word_fraction_after_shuffle'] for p in PHASES},'wrapper_sha256':sha(__file__),'base_wrapper_sha256':BASE_HASH})
 print('SEED DESIGN PASS',seed,flush=True)

def run(seed,rho,mode):
 m=mod();m.legacy_gate(); target=dest(seed,rho,mode);assert not target.exists(),target
 d=json.loads((design_path(seed)/'design.json').read_text());assert d['source_sha256']==sha(SRC) and d['keys_sha256']==sha(design_path(seed)/'keys.npz')
 for p in PHASES:assert d['data_sha256'][p]==sha(ROOT/'data_v2'/f'{p}.pkl')
 z=dict(np.load(design_path(seed)/'keys.npz',allow_pickle=False));dp=OUT/'designs'/f'dose{rho}_seed{seed}.json';dose=json.loads(dp.read_text()) if rho!='0' else None
 if dose:assert dose['keys_sha256']==d['keys_sha256'] and dose['base_design_sha256']==sha(design_path(seed)/'design.json') and dose['wrapper_sha256']==sha(__file__)
 def inject(eeg,row,phase,index):
  if rho=='0':return eeg
  off=z[phase+'_offsets'];a,b=off[index:index+2];key=z[phase+'_keys'][a:b];D=z[phase+'_design'][a:b];assert len(key)==len(eeg)
  return (eeg+float(dose['amplitude'])*m.component(row,key,D,z['Q'],z['W'])).astype(np.float32)
 def gate(data,donors,em,es):
  assert np.array_equal(em,z['mu']) and np.array_equal(es,z['sd'])
  for p in PHASES:
   ids,mp=donors[p];assert np.array_equal(ids,z[p+'_eligible']) and np.array_equal([mp[i] for i in ids],z[p+'_donors'])
 s=SRC.read_text();edits=[('class AuditDataset(Dataset):','gate(data, donors, em, es)\n\nclass AuditDataset(Dataset):'),('eeg = normalize(r["eeg"], em, es)','eeg = inject(normalize(r["eeg"], em, es), r, self.phase, i)'),('eeg = normalize(donor["eeg"], em, es)','eeg = inject(normalize(donor["eeg"], em, es), donor, self.phase, self.mapping[i])'),('out = ROOT / "results" / args.tag / f"{args.mode}_seed{args.seed}"',f'out = Path({str(target)!r})')]
 for old,new in edits:assert s.count(old)==1,old;s=s.replace(old,new)
 sys.argv=[str(SRC),'--mode',mode,'--seed',str(seed),'--epochs','1','--batch-size','16','--lr','2e-5','--tag','EA_full'];exec(compile(s,str(SRC),'exec'),{'__file__':str(SRC),'__name__':'__main__','inject':inject,'gate':gate})
 rows=read(target/'predictions.csv');old=ROOT/'results/final'/f'{mode}_seed{seed}/predictions.csv';ref=read(old);assert len(rows)==len(ref)==602 and [(r['subject'],r['reference']) for r in rows]==[(r['subject'],r['reference']) for r in ref];met=json.loads((target/'metrics.json').read_text());assert met['retrieval_candidates']==51 and not met['teacher_forcing_eval']
 report={'seed':seed,'rho':rho,'mode':mode,'metrics':met,'unique_predictions':len({r['prediction'] for r in rows}),'design_sha256':sha(design_path(seed)/'design.json'),'dose_design_sha256':sha(dp) if dose else None,'prediction_sha256':sha(target/'predictions.csv'),'legacy_byte_identical':sha(old)==sha(target/'predictions.csv') if rho=='0' else None,'reused_pilot':False}
 write(target/'run_report.json',report)
 if rho=='0':assert report['legacy_byte_identical'],'Zero dose replay mismatch; preserve output and stop this line'
 (target/'COMPLETE').write_text('PASS\n')

def reuse():
 for rho in ('0','0.01'):
  for mode in MODES:
   old=PILOT/f'rho{rho}_{mode}_seed42';target=dest(42,rho,mode)
   if target.exists():
    assert (target/'COMPLETE').is_file() and sha(target/'predictions.csv')==sha(old/'predictions.csv');continue
   target.mkdir(parents=True); files=['predictions.csv','metrics.json','legacy_check.json' if rho=='0' else 'pilot_report.json']
   for f in files:shutil.copy2(old/f,target/f)
   write(target/'run_report.json',{'reused_pilot':True,'source':str(old),'prediction_sha256':sha(old/'predictions.csv'),'rho':rho,'mode':mode,'seed':42,'dose_design_sha256':sha(OUT/'designs'/f'dose{rho}_seed42.json') if rho!='0' else None,'legacy_byte_identical':True if rho=='0' else None})
   (target/'COMPLETE').write_text('REUSED VERIFIED PILOT\n')

def aggregate():
 keys=None;rowsout=[];A=[]
 def f1(p,r):return 2*sum((p&r).values())/max(1,sum(p.values())+sum(r.values()))
 for seed in SEEDS:
  d0=[]
  for rho in DOSES:
   modes=[]
   for mode in MODES:
    t=dest(seed,rho,mode);assert (t/'COMPLETE').is_file();p=sorted(read(t/'predictions.csv'),key=lambda r:(r['subject'],r['reference']));k=[(r['subject'],r['reference']) for r in p];assert len(k)==len(set(k))==602
    if keys is None:keys=k;refs=sorted(set(r for s,r in k));assert len(refs)==51; cand=[Counter(r.lower().split()) for r in refs]
    assert keys==k;aa=[]
    for row in p:
     hyp=Counter(row['prediction'].lower().split());ref=Counter(row['reference'].lower().split());scores=np.array([f1(hyp,c) for c in cand]);q=scores[refs.index(row['reference'])];ties=int(np.sum(scores==q));better=int(np.sum(scores>q));aa.append([sum((hyp&ref).values()),sum(hyp.values()),sum(ref.values()),f1(hyp,ref),float(better==0)/ties,1+better+(ties-1)/2])
    a=np.array(aa);met=json.loads((t/'metrics.json').read_text());w=np.ones(len(a));z=a.sum(0);b=100*z[0]/max(1,z[1])*min(1,np.exp(1-z[2]/max(1,z[1])));assert np.allclose([b,*a[:,3:].mean(0)],[met['bleu1'],met['token_f1'],met['retrieval_top1'],met['retrieval_mean_rank']],atol=1e-10)
    r=json.loads((t/'run_report.json').read_text());dose=json.loads((OUT/'designs'/f'dose{rho}_seed{seed}.json').read_text()) if rho!='0' else None
    rowsout.append({'seed':seed,'rho':float(rho),'mode':mode,'bleu1':met['bleu1'],'token_f1':met['token_f1'],'retrieval_top1':met['retrieval_top1'],'mean_rank':met['retrieval_mean_rank'],'unique_predictions':len({x['prediction'] for x in p}),'val_loss':met['history'][-1]['val_loss'],'reused_pilot':r['reused_pilot'],'actual_train_rho':dose['diagnostics']['train'][mode]['component_ratio'] if dose else 0,'actual_test_rho':dose['diagnostics']['test'][mode]['component_ratio'] if dose else 0});modes.append(a)
   d0.append(modes)
  A.append(d0)
 A=np.array(A);su,si=np.unique([k[0] for k in keys],return_inverse=True);st,ti=np.unique([k[1] for k in keys],return_inverse=True)
 def metric(a,w):
  z=(a*w[None,None,None,:,None]).sum(3);b=100*z[...,0]/np.maximum(1,z[...,1])*np.minimum(1,np.exp(1-z[...,2]/np.maximum(1,z[...,1])));return np.concatenate([b[...,None],z[...,3:]/w.sum()],axis=-1).mean(0)
 point=metric(A,np.ones(len(keys)));rng=np.random.default_rng(20261214);B=[]
 for _ in range(5000):
  w=np.bincount(rng.integers(0,len(su),len(su)),minlength=len(su))[si]*np.bincount(rng.integers(0,len(st),len(st)),minlength=len(st))[ti]
  if w.sum():B.append(metric(A[rng.integers(0,len(SEEDS),len(SEEDS))],w))
 B=np.stack(B);C=B[:,:,0]-B[:,:,1];P=point[:,0]-point[:,1];D=C-C[:,0:1];result={'metrics':['BLEU1','TokenF1','RetrievalTop1_fraction','MeanRank'],'seeds':SEEDS,'doses':list(map(float,DOSES)),'n_bootstrap':len(B),'inference':'crossed paired seed/subject/sentence bootstrap conditional on fixed split; no multiplicity adjustment; not equivalence or natural EEG sensitivity','conditions':{},'contrasts':{},'incremental_contrasts_vs_zero':{},'reused_pilot_runs':4,'new_runs':36,'scientific_validation':'PENDING'}
 for i,rho in enumerate(DOSES):
  result['conditions'][rho]={m:{'mean':point[i,j].tolist(),'ci95':np.quantile(B[:,i,j],[.025,.975],axis=0).tolist()} for j,m in enumerate(MODES)};result['contrasts'][rho]={'mean':P[i].tolist(),'ci95':np.quantile(C[:,i],[.025,.975],axis=0).tolist()};result['incremental_contrasts_vs_zero'][rho]={'mean':(P[i]-P[0]).tolist(),'ci95':np.quantile(D[:,i],[.025,.975],axis=0).tolist()}
 with (OUT/'results.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rowsout[0]));w.writeheader();w.writerows(rowsout)
 write(OUT/'summary.json',result);print('EA FULL 40/40 COMPLETE',flush=True)

def controller():
 # All checks are read-only until locks acquired. No other stage auto-starts.
 locks=[];uuids={}
 for g in GPUS:
  f=(H/f'.acl_followup_gpu_{g}.lock').open('a+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f);line=subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip();u,mem=[x.strip() for x in line.split(',')];assert int(mem)<=200,line;uuids[g]=u
 pilot_gate();OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True);(OUT/'designs').mkdir(exist_ok=True);(OUT/'runs').mkdir(exist_ok=True)
 cfg={'seeds':SEEDS,'rho':DOSES,'modes':MODES,'gpus':GPUS,'pilot_reused':4,'new_runs':36,'source_sha256':sha(SRC),'pilot_wrapper_sha256':BASE_HASH,'full_wrapper_sha256':sha(__file__),'user_authorized_priority_change':'EA full before remaining batch1','limitations':['train-calibrated nominal dose; report realized heldout dose','mask-aware correction fixed from train; no heldout refit','test nuisance not guaranteed orthogonal','OOV/missing features unchanged','pilot reuse; not independent replication']};cfg=json.loads(json.dumps(cfg));p=OUT/'execution_design.json';assert not p.exists() or json.loads(p.read_text())==cfg;write(p,cfg)
 py=_paths.PYTHON
 # CPU preparation sequential to avoid excessive host RAM. Same keys per seed across doses.
 for seed in SEEDS:
  log=OUT/'logs'/f'prepare_{seed}.log';print('PREPARE',seed,flush=True)
  with log.open('a') as f:subprocess.run([str(py),'-u',__file__,'prepare',str(seed)],env={**ENV,'CUDA_VISIBLE_DEVICES':''},stdout=f,stderr=subprocess.STDOUT,check=True)
 reuse();errors={};mutex=threading.Lock()
 # Two independent GPU lines, 18 new runs per GPU. Failed line stops only itself.
 jobs=[(seed,rho,m) for seed in SEEDS for rho in DOSES for m in MODES if not(seed==42 and rho in ('0','0.01'))]
 def worker(g,work):
  for seed,rho,m in work:
   t=dest(seed,rho,m);name=t.name
   try:
    if (t/'COMPLETE').exists():continue
    assert not t.exists(),f'Partial output {t}; inspect before retry'
    print('RUNNING',g,name,flush=True)
    with (OUT/'logs'/f'{name}.log').open('a') as f:subprocess.run([sys.executable,'-u',__file__,'run',str(seed),rho,m],env={**ENV,'CUDA_VISIBLE_DEVICES':uuids[g]},stdout=f,stderr=subprocess.STDOUT,check=True)
    assert (t/'COMPLETE').is_file();print('FINISHED',g,name,flush=True)
   except Exception as e:
    with mutex:errors[str(g)]={'job':name,'error':str(e)};write(OUT/'gate_failures.json',errors)
    traceback.print_exc();return
 ts=[threading.Thread(target=worker,args=(g,jobs[i::2])) for i,g in enumerate(GPUS)]
 for t in ts:t.start()
 for t in ts:t.join()
 assert not errors,errors
 aggregate();write(OUT/'COMPLETE.json',{'execution_status':'COMPLETE','runs':40,'new_runs':36,'reused_pilot':4,'scientific_validation':'PENDING','next_stage_started':False})
if __name__=='__main__':
 if len(sys.argv)==1:controller()
 elif sys.argv[1]=='prepare':prepare(int(sys.argv[2]))
 elif sys.argv[1]=='run':run(int(sys.argv[2]),sys.argv[3],sys.argv[4])
 elif sys.argv[1]=='aggregate':aggregate()
 else:raise ValueError(sys.argv)
