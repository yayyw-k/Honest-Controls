"""X1: same R13/EB matched panel, top-1 only. Never compute or tune log-score."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import csv,hashlib,json,pickle,runpy,os
from pathlib import Path
import numpy as np
B=_paths.WORK/'reading'
O=_paths.WORK/'followup/E_B_reading_floor/raw_post_TSR_top1only'
SRC=_paths.code('master5_artifact_controls.py');REF=B/'results/master4_reading.json'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
 assert sha(SRC)=='cb981f4aff9e481cf26ed42fc867117aff6860eb806d32fca44ab80bb8831cc0'
 assert sha(REF)=='30a0bc71309243f7f5ace3c4f4a9be2b25270f6cf9d14b1e74e1950d6916b623'
 assert not O.exists(), O
 O.mkdir(parents=True);os.chdir(B);ns=runpy.run_path(str(SRC));ref=json.loads(REF.read_text())['TSR']
 seed=20261201
 def load(p,texts):
  with np.load(p) as d:
   F=d['frp'][:,:,2:].reshape(len(d['frp']),-1);E=d['et'][:,:8];K=[(texts[int(i)],int(j),str(w).lower()) for i,j,w in zip(d['sent'],d['widx'],d['word'])];eye=d['eye_r'] if 'eye_r' in d else None
  m={};dup=set()
  for i,k in enumerate(K):
   if k in m:dup.add(k)
   if np.isfinite(F[i]).all() and np.isfinite(E[i]).all() and any(c.isalpha() for c in k[2]):m[k]=i
  return F,{k:i for k,i in m.items() if k not in dup},eye
 paths=sorted((B/'frp_matched').glob('TSR_*.npz'));assert len(paths)>=12
 raw={};dec={};eye={};keys={};input_hashes={}
 for p in paths[:12]:
  s=p.stem.split('_',1)[1];q=B/'frp_deconv_matched'/p.name;f=B/'features'/f'TSR_{s}.pkl'
  with f.open('rb') as fp:texts=[v['text'] for v in pickle.load(fp)]
  F,a,_=load(p,texts);G,b,eye[s]=load(q,texts);raw[s]=(F,a);dec[s]=(G,b);keys[s]=set(a)&set(b)
  for x in (p,q,f):input_hashes[str(x)]=sha(x)
 subjects=list(raw)[:10];cal=list(raw)[10:];assert cal==['ZMG','ZPH'],cal
 common=sorted(set.intersection(*(keys[s] for s in subjects)))
 assert len(common)==ref['common_words_before_block_trim']
 n=len(common);panel=np.random.default_rng(seed).permutation(n)[:n//64*64].reshape(-1,64);assert len(panel)>=2
 counts={s:len(set.intersection(*(keys[t] for t in subjects[:9]+[s]))) for s in cal};assert counts=={'ZMG':133,'ZPH':96},counts
 def align(D):return {s:D[s][0][[D[s][1][k] for k in common]] for s in subjects}
 R=align(raw);D=align(dec)
 def evaluate(M,kind):
  A={s:ns['z'](M[s]) for s in subjects};total=sum(A.values());out=[]
  for s in subjects:
   T=(total-A[s])/9;Q=A[s]
   if kind=='resid':
    refs=[t for t in subjects if t!=s];keep=np.sort(np.argsort(np.mean([eye[t] for t in refs],axis=0))[:85]);cols=(keep[:,None]*12+np.arange(12)).ravel();Q=Q[:,cols];T=T[:,cols]
   hits=[]
   for ids in panel:
    v=np.asarray(ns['corr'](Q[ids],T[ids]),dtype=np.float64);assert np.isfinite(v).all()
    right=v[np.arange(64),np.arange(64)];hits.extend(((v>right[:,None]).sum(1)==0)/(v==right[:,None]).sum(1))
   out.append(float(np.mean(hits)))
  return np.array(out)
 obs={'raw':evaluate(R,'raw'),'resid':evaluate(D,'resid')}
 for kind,target in [('raw',.01796875),('resid',.02265625)]:
  assert subjects==ref[kind]['subjects'] and len(panel)*64*10==ref[kind]['queries']
  assert abs(obs[kind].mean()-ref[kind]['top1'])<1e-10 and abs(obs[kind].mean()-target)<1e-10
  print('R13 TOP1 PASS',kind,obs[kind].mean(),flush=True)
 dump(O/'design.json',dict(task='TSR',subjects=subjects,calibration_keys=counts,min_calibration_keys=128,metric_policy='top1 only; bits not computed (calibration gate failed)',preprocessing_null_audit='incomplete',null_definition={'raw_shuffle':'shuffle raw-derived epoch features before scoring','post_deconv_shuffle':'shuffle deconvolution-derived epoch features after original fit/apply; not continuous-input null'},claims_scope='No valid continuous pre-deconvolution matched null; no cross-task difference test',candidates=64,template_count=9,window_ms=[0,600],frequency_hz=[.5,15],n_common=n,panel_seed=seed,donor_seed=20261215,donor_repeats=20,source_sha256=sha(SRC),reference_sha256=sha(REF),input_sha256=input_hashes,wrapper_sha256=sha(Path(__file__))))
 words=np.array([k[2] for k in common]);mx=np.unique(words,return_counts=True)[1].max();assert 2*mx<=n
 maps={};null={'raw':[],'resid':[]}
 for rep in range(20):
  donors={}
  for i,s in enumerate(subjects):
   rng=np.random.default_rng(np.random.SeedSequence([20261215,rep,i,2]));o=rng.permutation(n);o=o[np.argsort(words[o],kind='stable')];shift=int(rng.integers(mx,n-mx+1));p=np.empty(n,int);p[o]=np.roll(o,shift);assert len(np.unique(p))==n and np.all(words[p]!=words);donors[s]=p;maps[f'{rep}_{s}']=p
  null['raw'].append(evaluate({s:R[s][donors[s]] for s in subjects},'raw'))
  null['resid'].append(evaluate({s:D[s][donors[s]] for s in subjects},'resid'))
  print('SHUFFLE',rep+1,'/20',flush=True)
 np.savez_compressed(O/'TSR_donor_maps.npz',**maps);dump(O/'TSR_common_keys.json',common)
 ix=np.random.default_rng(seed).integers(0,10,(5000,10));rows=[];scores={}
 for k in ['raw','resid']:
  A=np.array(null[k]);o=obs[k];d=o-A.mean(0);ci=np.quantile(d[ix].mean(1),[.025,.975])
  rows.append(dict(task='TSR',condition='raw_shuffle' if k=='raw' else 'post_deconv_shuffle',metric='top1',observed=float(o.mean()),null_mean=float(A.mean()),observed_minus_null=float(d.mean()),ci_low=float(ci[0]),ci_high=float(ci[1]),repeats=20));scores[k]={'observed_subject_top1':o.tolist(),'null_subject_top1':A.tolist()}
 with (O/'results.csv').open('x') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 dump(O/'summary.json',dict(metric_policy='top1 only; bits not computed (calibration gate failed)',rows=rows,subjects=subjects,common_words=n,queries=len(panel)*64*10,chance=1/64,scores=scores,inference='subject bootstrap conditional on fixed templates and donor ensemble; no equivalence decision',pre_deconv='not run',preprocessing_null_audit='incomplete',unverified_operations=['continuous pre-deconvolution donor replacement','refit/apply deconvolution on continuous donor EEG','full preprocessing target-null preservation'],interpretation='Task-specific detected or unresolved excess; no cross-task difference or equivalence claim'))
 (O/'COMPLETE').write_text('X1 top-1 only; original strict128 bits gate remains failed\n')
 print('X1 COMPLETE',O,flush=True)
if __name__=='__main__':main()
