"""Y6: subject-aware probe, frozen v3. Reuse unchanged Y4/X4 data and MLP."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import sys,os,datetime,csv,json,hashlib
from pathlib import Path
import numpy as np
H=_paths.WORK
SRC=_paths.code('y4.py').parent
sys.path.insert(0,str(SRC))
import y4 as y
P=y.P
O=Path(sys.argv[1])
SEEDS=(42,123,312)
RHO=.003; MIN=.80; DELTA=.02
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(name,obj):
 (O/name).write_text(json.dumps(obj,indent=2,allow_nan=False,default=str)+'\n')
def table(name,rows):
 if not rows:return
 with (O/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
  w.writeheader();w.writerows(rows)
assert not O.exists()
assert sha(SRC/'y4.py')=='22cfe0a484bdf65ee912b3199d29fbacfef82b34d69400e8dea90ff8f5845085'
assert sha(SRC/'r9word_original.py')=='e5984498e70547bda26bc785930c4473e5ea7031114fed0cda5549d2482e42d5'
O.mkdir(parents=True)
write('design.json',{
 'experiment':'Y6 subject-aware probe, v3 1220','post_hoc':True,
 'created_at':datetime.datetime.now().astimezone().isoformat(),
 'data_seed':42,'mlp_seeds':SEEDS,'target':'BART768','rho':RHO,'delta_top1':DELTA,
 'data':'unchanged Y4.prepare (X4/R9-word split, slots, matched donors)',
 'subject_id':'12 dimensions, lexically sorted TRAIN subject IDs, zero-based index fixed before inference; assert all splits covered and shuffled donors within subject',
 'per_subject_standardization':'input EEG features only, train fit per subject, condition-specific; append subject one-hot after nuisance regression and standardization; original MLP train standardization of resulting input retained',
 'code':'c_s=A_s k; A_s entries N(0,1/768), seed 20261225 + zero-based index; k exactly standardized BART768 key in Y4.prepare; no extra code normalization, raw finite EEG mask; train EA variance ratio calibrates common amplitude; inject before nuisance',
 'gate':'validation top1 >= 0.80 for ALL three subject-aware seeds, separately raw and residualized; raw gate failure stops; residual gate failure excludes only that natural path and is recorded. Shared non-subject X4 MLP on same injection is diagnostic only',
 'gate_test':'no test forward: use val input in test slot of unchanged MLP helper, no test scoring',
 'natural':'only after applicable gate passes; subject-aware EEG versus original matched shuffle, same inputs/targets and nuisance transforms as X4',
 'metric':'within-sentence Top1; 5000 paired crossed subject x sentence x model seed bootstrap (Y4 implementation)',
 'decision':'CI lower >0 detected; CI fully within +/-0.02 small/equivalent at specified delta; CI upper <0 reverse; otherwise unresolved. Both detected and small may hold.',
 'source_sha256':{p.name:sha(p) for p in (SRC/'y4.py',SRC/'r9word_original.py',Path(__file__))},
 'scope':'subject-specific linear oracle in seen subjects; not general sensitivity to unknown subjects or all forms of EEG information'
})
S=y.prepare()
E=S['E']; G=S['G']
Yraw={p:E[S['L'][p]] for p in P}
Yres=y.transform(Yraw,S['D'],True)
subs=sorted(set(map(str,S['S']['train'])))
assert len(subs)==12,subs
ix={s:i for i,s in enumerate(subs)}
slot_s={}
for p in P:
 ids,mp=S['donors'][p]
 assert all(str(S['data'][p][i]['subject'])==str(S['data'][p][mp[i]]['subject']) for i in ids),'donor subject mismatch'
 assert set(map(str,S['S'][p]))<=set(subs)
 slot_s[p]=np.array([ix[str(x)] for x in S['S'][p]],dtype=int)[G[p]]
write('subjects.json',{'ordered_subjects':subs,'slot_counts':{p:np.bincount(slot_s[p],minlength=12).tolist() for p in P}})
# Codes use same train-standardized BART target keys as Y4.
tables=[]; rng_hash={}
for s,i in ix.items():
 a=np.random.default_rng(20261225+i).normal(0,1/np.sqrt(768),(2520,768))
 rng_hash[s]=hashlib.sha256(a.tobytes()).hexdigest()
 tables.append((S['K']@a.T).astype(np.float32))
rec={};don={}
for p in P:
 rec[p]=np.zeros_like(S['X']['eeg'][p]);don[p]=np.zeros_like(S['X']['shuffle'][p])
 for i,tab in enumerate(tables):
  sel=slot_s[p]==i;rec[p][sel]=tab[S['L'][p][sel]]
  dc=sel & (S['LD'][p]>=0);don[p][dc]=tab[S['LD'][p][dc]]
 rec[p]*=S['C']['rec'][p];don[p]*=S['C']['don'][p]
amps,diag=y.dose(S,rec,don);amp=amps[RHO]
write('dose.json',{'rho':RHO,'amplitude':amp,'train_diagnostics':diag[str(RHO)],'matrix_hashes':rng_hash})
del tables,don
def aware(X):
 # Never fit any statistics on validation or test.
 Y={p:np.empty((len(X[p]),2520+12),np.float32) for p in P}
 for i in range(12):
  b=X['train'][slot_s['train']==i]
  assert len(b)>1
  mu=b.mean(0,dtype=np.float64);sd=b.std(0,dtype=np.float64);sd=np.maximum(sd,1e-8)
  for p in P:
   ok=slot_s[p]==i
   Y[p][ok,:2520]=(X[p][ok]-mu)/sd
   Y[p][ok,2520:]=0
   Y[p][ok,2520+i]=1
 return Y

gate=[];passes={}
for resid in (False,True):
 yy=Yres if resid else Yraw
 code=y.transform({p:S['X']['eeg'][p]+amp*rec[p] for p in P},S['D'],resid)
 for probe in ('subject_aware','shared_X4'):
  xx=aware(code) if probe=='subject_aware' else code
  # unchanged helper returns predictions for its test input: map this to val
  gateX={**xx,'test':xx['val']};gateY={**yy,'test':yy['val']}
  for seed in SEEDS:
   print('RUNNING GATE',resid,probe,seed,flush=True)
   pred,sel=y.mlp(gateX,gateY,seed)
   score=y.top1(pred['val'],yy['val'],G['val'])[3]
   row={'probe':probe,'nuisance_removed':resid,'seed':seed,'val_top1':score,'passed':bool(score>=MIN),'lr':sel['lr'],'wd':sel['wd'],'best_epoch':sel['best_epoch']}
   gate.append(row);table('gate.csv',gate)
   write(f'gate_{probe}_resid{int(resid)}_seed{seed}_selection.json',sel)
   print('FINISHED GATE',row,flush=True)
  del xx,gateX,gateY
 passes[resid]=all(r['passed'] for r in gate if r['nuisance_removed']==resid and r['probe']=='subject_aware')
 del code
 if not resid and not passes[False]:
  write('summary.json',{'outcome':'GATE_FAILED','gate':gate,'natural_executed':False,'scientific_validation':'PENDING'})
  write('COMPLETE.json',{'execution_status':'COMPLETE','outcome':'GATE_FAILED','scientific_validation':'PENDING'})
  (O/'COMPLETE').write_text('Y6 failed fixed gate; stopped without natural EEG test\n')
  sys.exit(0)

W=y.boot_weights(S);g=G['test'];nquery=len(S['T']['test'])
hits={};results=[];query_rows=[]
for resid in (False,True):
 if not passes[resid]:continue
 yy=Yres if resid else Yraw
 for cond in ('eeg','shuffle'):
  xx=aware(y.transform(S['X'][cond],S['D'],resid))
  for seed in SEEDS:
   print('RUNNING NATURAL',resid,cond,seed,flush=True)
   pred,sel=y.mlp(xx,yy,seed)
   h,v,n,top,ch=y.top1(pred['test'],yy['test'],g)
   agg=np.bincount(g,weights=h*v,minlength=nquery);den=np.bincount(g,weights=v,minlength=nquery)
   boot=(W@agg)/(W@den);assert np.isfinite(boot).all()
   hits[(resid,cond,seed)]=boot
   row={'nuisance_removed':resid,'condition':cond,'seed':seed,'top1':top,'chance':ch,'ci_low':float(np.quantile(boot[1:],.025)),'ci_high':float(np.quantile(boot[1:],.975)),'lr':sel['lr'],'wd':sel['wd'],'best_epoch':sel['best_epoch']}
   results.append(row)
   for j in range(nquery):query_rows.append({'nuisance_removed':resid,'condition':cond,'seed':seed,'query':j,'subject':S['S']['test'][j],'reference':S['T']['test'][j],'correct':float(agg[j]),'valid':float(den[j])})
   table('results.csv',results);table('paired_query_hits.csv',query_rows)
   write(f'natural_{cond}_resid{int(resid)}_seed{seed}_selection.json',sel)
   print('FINISHED NATURAL',row,flush=True)
  del xx
contrasts=[]
ixb=np.random.default_rng(y.SEED_BOOT).integers(3,size=(5000,3));cols=np.arange(1,5001)[:,None]
for resid in (False,True):
 if not passes[resid]:continue
 d=np.stack([hits[resid,'eeg',s]-hits[resid,'shuffle',s] for s in SEEDS])
 b=d[ixb,cols].mean(1);lo,hi=np.quantile(b,[.025,.975])
 contrasts.append({'nuisance_removed':resid,'contrast':'eeg-shuffle','mean':float(d[:,0].mean()),'ci_low':float(lo),'ci_high':float(hi),'detected':bool(lo>0),'equivalent_within_delta':bool(lo>=-DELTA and hi<=DELTA),'reverse':bool(hi<0),'delta':DELTA})
table('contrasts.csv',contrasts)
write('summary.json',{'outcome':'GATE_PASSED','gate':gate,'gate_pass_by_nuisance':passes,'results':results,'contrasts':contrasts,'scientific_validation':'PENDING'})
write('COMPLETE.json',{'execution_status':'COMPLETE','outcome':'GATE_PASSED','natural_runs':len(results),'scientific_validation':'PENDING'})
(O/'COMPLETE').write_text('Y6 complete\n')
