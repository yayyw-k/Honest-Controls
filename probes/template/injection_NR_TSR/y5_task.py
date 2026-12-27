"""Y5 v3: word-specific time-domain oracle on SR. CPU only, no historical writes."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3])); import paths as _paths
import os,sys,json,csv,hashlib,pickle,datetime,shutil,runpy
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter,sosfiltfilt
H=_paths.WORK; B=H/'reading'
TASK=sys.argv[2];assert TASK in ('SR','TSR')
OLD=H/'followup/E_B_reading_floor'/{'SR':'raw_post_SR','TSR':'raw_post_TSR_top1only'}[TASK]
O=Path(sys.argv[1])
SRC=_paths.code('frp_extract_matched.py'); MASTER=_paths.code('master5_artifact_controls.py')
REF=B/'results/master4_reading.json'
SEEDS=(20261222,20261223,20261224); RHOS=(.001,.003,.01,.03)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(name,x): (O/name).write_text(json.dumps(x,indent=2,allow_nan=False,default=str)+'\n')
def table(name,rows):
 if not rows:return
 with (O/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
assert not O.exists()
assert shutil.disk_usage(H).free>=10*1024**3
assert sha(MASTER)=='cb981f4aff9e481cf26ed42fc867117aff6860eb806d32fca44ab80bb8831cc0'
assert sha(REF)=='30a0bc71309243f7f5ace3c4f4a9be2b25270f6cf9d14b1e74e1950d6916b623'
O.mkdir(parents=True)
write('design.json',{
 'experiment':'Y5 time-domain oracle, frozen v3 1220','post_hoc':True,
 'created_at':datetime.datetime.now().astimezone().isoformat(),'task':TASK,'seeds':SEEDS,'rhos':RHOS,
 'data':'original E-B '+TASK+' common keys and archived 20 donor maps; first 10 sorted subjects; raw path only',
 'candidate_panel':'original master4 fixed disjoint 64-way blocks (seed 20261201), 9 other subjects mean',
 'waveform':'per lowercased word; rank1 Gaussian 105-channel spatial vector times Gaussian 300-sample temporal vector filtered 0.5-15 Hz with original 4th-order Butterworth, 500Hz; support 0-600ms; shared or independently generated for each subject; sorted lexical vocabulary and subject order',
 'dose':'per-subject calibration epochs from raw same-task occurrences outside ALL sentences in archived common keys (no shared train split in original template probe); pre-fixed minimum 64 calibration epochs each, otherwise STOP. Per-channel temporal variance averaged across calibration epochs; rho=comp/(base+comp) before downstream filtering, amplitude sqrt(rho/(1-rho)*base_var/code_var)',
 'injection':'isolated epoch oracle added before original sentence-length zero-phase filter. Exploit linearity: embed waveform in zeros at the true fixation, filter full sentence-length component, baseline-correct and bin; add to original filtered FRP. Equivalent to independently injecting each target epoch into its original raw sentence then filtering; not simultaneous continuous multiple-word injection. No deconvolution.',
 'normalization':'original master4 within-subject z over all common keys, identical for observed and each shuffled condition',
 'null':'20 exact archived subjectwise bijective donor maps applied to injected data before templates, no recomputation of maps',
 'metric':'top1 fractional ties; no bits. Observed minus donor-mean null',
 'bootstrap':'5000 paired crossed subject x lexical-word-type x waveform seed (equal seed weight); natural reference has no waveform seed; fixed candidate panel and donor ensemble',
 'bootstrap_seed':20261215,'decision':'95% CI lower>0 detected; minimum tested shared rho passing; subject-specific null is consistent with limitation of shared templates, not proof of absence',
 'reference_sha256':sha(REF),'source_sha256':{p.name:sha(p) for p in [SRC,MASTER,Path(__file__)]}
})
os.chdir(B)
m=runpy.run_path(str(MASTER),run_name='y5_master')
e=runpy.run_path(str(SRC),run_name='y5_extract')
PRE,POST,BIN=e['PRE'],e['POST'],e['BIN']
assert (PRE,POST,BIN)==(50,300,25)
SOs=butter(4,[.5,15],btype='bandpass',fs=500,output='sos')
common=[tuple(k) for k in json.loads((OLD/f'{TASK}_common_keys.json').read_text())]
assert common==sorted(common) and len(set(common))==len(common)
n=len(common); panel=np.random.default_rng(20261201).permutation(n)[:n//64*64].reshape(-1,64)
assert len(panel)>=2
flat=panel.ravel(); words=np.array([str(k[2]).lower() for k in common])
paths=sorted((B/'frp_matched').glob(f'{TASK}_*.npz'))[:10]
subs=[p.stem.split('_',1)[1] for p in paths]; assert len(subs)==10
ref=json.loads(REF.read_text())[TASK]['raw']
assert subs==ref['subjects'] and len(flat)*10==ref['queries']
assert len(common)==json.loads(REF.read_text())[TASK]['common_words_before_block_trim']
archive=np.load(OLD/f'{TASK}_donor_maps.npz',allow_pickle=False)
maps={}
for i,s in enumerate(subs):
 for rep in range(20):
  p=archive[f'{rep}_{s}']
  assert np.array_equal(np.sort(p),np.arange(n)) and np.all(words[p]!=words)
  maps[rep,s]=p
write('data_identity.json',{'subjects':subs,'common_keys_sha256':sha(OLD/f'{TASK}_common_keys.json'),'donor_maps_sha256':sha(OLD/f'{TASK}_donor_maps.npz'),'panel_sha256':hashlib.sha256(panel.tobytes()).hexdigest(),'n_common':n,'n_scored':len(flat),'n_queries':len(flat)*10})
# Recover raw timing, verify exact original pipeline's filtered features and calculate
# subject-specific variance from independent calibration sentences.
keyset=set(common); sentences={k[0] for k in common}
base={}; loc={}; calvar={}; calwords={}; extraction={}
for s,path in zip(subs,paths):
 print('EXTRACT',s,flush=True)
 with (B/'features'/f'{TASK}_{s}.pkl').open('rb') as f:texts=[x['text'] for x in pickle.load(f)]
 with np.load(path,allow_pickle=False) as z:
  fr=z['frp']; et=z['et']; keys=[(texts[int(a)],int(b),str(c).lower()) for a,b,c in zip(z['sent'],z['widx'],z['word'])]
 good={}; dup=set()
 for j,k in enumerate(keys):
  if k in good:dup.add(k)
  if np.isfinite(fr[j]).all() and np.isfinite(et[j,:8]).all() and any(c.isalpha() for c in k[2]):good[k]=j
 assert not keyset&dup and keyset<=set(good)
 chosen={keys[j]:j for j in (good[k] for k in common)}
 lookup={k:i for i,k in enumerate(common)}
 src=B/'data'/'zuco1'/TASK/f'results{s}_{TASK}.mat'
 sd=loadmat(src,squeeze_me=True,struct_as_record=False)['sentenceData']
 pos=[None]*n; cv=[]; cw=Counter();checked=0;maxerr=0.
 for si,sent in enumerate(np.atleast_1d(sd)):
  R=np.asarray(sent.rawData,float); ws=sent.word
  if R.ndim!=2 or R.shape[0]!=105 or not isinstance(ws,np.ndarray) or not ws.size or not np.isfinite(R).all() or R.shape[1]<=30:continue
  # Calibration and evaluation are disjoint by sentence text.
  iscal=texts[si] not in sentences
  wanted=[(wi,w,(texts[si],wi,str(w.content).lower())) for wi,w in enumerate(np.atleast_1d(ws))]
  if not iscal and not any(k in chosen for _,_,k in wanted):continue
  ix={}
  for t,v in enumerate(R[0]):ix.setdefault(float(v),[]).append(t)
  F=None if iscal else sosfiltfilt(SOs,R,axis=1)
  for wi,w,k in wanted:
   if not iscal and k not in chosen:continue
   if e['scal'](w.nFixations)<=0:continue
   seg=e['seg_list'](w)
   if not seg:continue
   t0=e['onset_of'](seg[0],R,ix)
   if t0 is None or t0<PRE or t0+POST>R.shape[1]:continue
   if iscal:
    if not any(c.isalpha() for c in k[2]):continue
    cv.append(float(R[:,t0:t0+POST].var(axis=1).mean()));cw[k[2]]+=1
    continue
   q=lookup[k]
   assert pos[q] is None
   ep=F[:,t0-PRE:t0+POST];ep=ep-ep[:,:PRE].mean(1,keepdims=True)
   b=ep.reshape(105,-1,BIN).mean(2).astype(np.float32)
   diff=float(np.max(np.abs(b-fr[chosen[k]])));maxerr=max(maxerr,diff)
   assert np.allclose(b,fr[chosen[k]],atol=1e-5,rtol=1e-6),(s,k,diff)
   pos[q]=(int(t0),int(R.shape[1]));checked+=1
 del sd
 assert checked==n and all(p is not None for p in pos),(s,checked,n)
 assert len(cv)>=64 and np.mean(cv)>0,(s,'insufficient disjoint calibration epochs',len(cv))
 loc[s]=pos;base[s]=fr[[good[k] for k in common],:,2:].reshape(n,-1).astype(np.float32)
 calvar[s]=float(np.mean(cv));calwords[s]=cw
 extraction[s]={'n_calibration_epochs':len(cv),'base_variance':calvar[s],'n_verified':checked,'max_raw_replay_error':maxerr,'mat_sha256':sha(src),'frp_sha256':sha(path)}
 print('EXTRACTED',s,extraction[s],flush=True)
 write('calibration.json',extraction)
# Same top1 math and templates as original master4; retain query-level hits.
def evaluate(M):
 A={s:m['z'](M[s]) for s in subs};total=sum(A.values());out=[]
 for s in subs:
  Q=A[s]; T=(total-Q)/9;h=[]
  for ids in panel:
   v=np.asarray(m['corr'](Q[ids],T[ids]),np.float64);assert np.isfinite(v).all();right=v[np.arange(64),np.arange(64)]
   h.extend(((v>right[:,None]).sum(1)==0)/(v==right[:,None]).sum(1))
  out.append(h)
 return np.asarray(out,float)
def pair(M):
 obs=evaluate(M);null=np.zeros_like(obs)
 for rep in range(20):
  null+=evaluate({s:M[s][maps[rep,s]] for s in subs})
 return obs,null/20
obs0,null0=pair(base)
assert abs(obs0.mean()-ref['top1'])<1e-10,(obs0.mean(),ref['top1'])
# Original E-B SR result must also agree wherever machine-readable.
arch=list(csv.DictReader((OLD/'results.csv').open()))
raw=[r for r in arch if r.get('condition')=='raw_shuffle' and r.get('metric')=='top1']
if raw:
 assert abs(float(raw[0]['observed'])-obs0.mean())<1e-10
 assert abs(float(raw[0]['null_mean'])-null0.mean())<1e-10
write('baseline.json',{'natural_observed':float(obs0.mean()),'natural_null':float(null0.mean()),'archived_null_checked':bool(raw),'chance':1/64})
print('BASELINE PASS',float(obs0.mean()),float(null0.mean()),flush=True)
# Calibrated rank-1 waveforms. Filter component separately as a linear operation.
vocab=sorted(set(words)|set().union(*(set(c) for c in calwords.values())))
def waveforms(seed,kind):
 rng=np.random.default_rng(seed)
 tables={}
 for key in (['shared'] if kind=='shared' else subs):
  t={}
  for w in vocab:
   u=rng.normal(size=105);v=sosfiltfilt(SOs,rng.normal(size=POST))
   t[w]=(u,v)
  tables[key]=t
 return tables
def component(t,positions):
 arr=np.empty((n,105*12),np.float32)
 for j,w in enumerate(words):
  u,v=t[w];a,b=positions[j];z=np.zeros(b,float);z[a:a+POST]=v
  f=sosfiltfilt(SOs,z);ep=f[a-PRE:a+POST];ep-=ep[:PRE].mean()
  arr[j]=(u[:,None]*ep.reshape(-1,BIN).mean(1)[None,:])[:,2:].reshape(-1)
 return arr
# Preserve actual query-level contrasts in compressed numeric file, plus controlled stats.
D={};rows=[];dose=[]
for seed in SEEDS:
 for kind in ('shared',):
  t=waveforms(seed,kind)
  comps={};amp={}
  for s in subs:
   tab=t['shared' if kind=='shared' else s]
   cv=sum(c*float(np.mean(u*u)*np.var(v)) for w,c in calwords[s].items() for u,v in [tab[w]])/sum(calwords[s].values())
   assert cv>0
   amp[s]={rho:float(np.sqrt(rho/(1-rho)*calvar[s]/cv)) for rho in RHOS}
   comps[s]=component(tab,loc[s])
   dose.extend({'seed':seed,'kind':kind,'subject':s,'rho':rho,'amplitude':amp[s][rho],'raw_base_variance':calvar[s],'raw_code_variance':cv,'realized_train_ratio':(amp[s][rho]**2*cv)/(calvar[s]+amp[s][rho]**2*cv)} for rho in RHOS)
  table('dose.csv',dose)
  for rho in RHOS:
   assert shutil.disk_usage(H).free>=10*1024**3
   print('RUNNING',seed,kind,rho,flush=True)
   M={s:base[s]+np.float32(amp[s][rho])*comps[s] for s in subs}
   obs,null=pair(M);delta=obs-null
   D[(kind,rho,seed)]=delta
   rows.append({'seed':seed,'kind':kind,'rho':rho,'observed':float(obs.mean()),'null_mean':float(null.mean()),'gap':float(delta.mean()),'n_queries':len(flat)*10})
   table('results.csv',rows)
   np.savez_compressed(O/'partial_query_deltas.npz',**{f'{k}_{r}_{s}':a for (k,r,s),a in D.items()})
   print('FINISHED',rows[-1],flush=True)
# Crossed bootstrap: lexical word clusters preserve repeated word occurrences.
uw,wi=np.unique(words[flat],return_inverse=True); ng=len(uw)
den=np.bincount(wi,minlength=ng)
rng=np.random.default_rng(20261215)
def aggregate(a,seeded):
  # a: seeds x subjects x scored query positions
  g=np.stack([[np.bincount(wi,weights=r,minlength=ng) for r in mat] for mat in a])
  out=[];attempts=0
  while len(out)<5000:
   attempts+=1;assert attempts<100000
   sw=np.bincount(rng.integers(10,size=10),minlength=10)
   ww=np.bincount(rng.integers(ng,size=ng),minlength=ng)
   d=float(sw.sum()*(den@ww))
   if not d:continue
   z=g[rng.integers(len(g),size=len(g))].mean(0) if seeded else g[0]
   out.append(float(np.einsum('i,ij,j->',sw,z,ww)/d))
  lo,hi=np.quantile(out,[.025,.975]);return float(a.mean()),float(lo),float(hi)
contrasts=[]
v,lo,hi=aggregate(np.array([obs0-null0]),False)
contrasts.append({'kind':'natural','rho':0.,'mean':v,'ci_low':lo,'ci_high':hi,'detected':lo>0})
for kind in ('shared',):
 for rho in RHOS:
  v,lo,hi=aggregate(np.stack([D[kind,rho,s] for s in SEEDS]),True)
  contrasts.append({'kind':kind,'rho':rho,'mean':v,'ci_low':lo,'ci_high':hi,'detected':lo>0})
table('contrasts.csv',contrasts)
passed=[r['rho'] for r in contrasts if r['kind']=='shared' and r['detected']]
write('summary.json',{'results':rows,'contrasts':contrasts,'min_shared_detected_rho':min(passed) if passed else None,'natural_reference':contrasts[0],'scope':'raw FRP only; independent per-epoch injection before original continuous filter; shared-template sensitivity does not imply sensitivity to subject-specific patterns','scientific_validation':'PENDING'})
np.savez_compressed(O/'query_deltas.npz',subjects=subs,word=words[flat],panel=flat,natural=obs0-null0,**{f'{k}_{r}_{s}':a for (k,r,s),a in D.items()})
write('COMPLETE.json',{'execution_status':'COMPLETE','scientific_validation':'PENDING','runs':len(rows),'donor_maps':20,'bootstrap':5000,'task':TASK})
(O/'COMPLETE').write_text('Y5 complete\n');print('Y5 COMPLETE',flush=True)
