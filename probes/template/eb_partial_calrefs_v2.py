"""R13 reproduction + two exact epoch-level nulls. No claim of pre-deconv null.
Calibration: two extra query subjects, nine fixed reference subjects from the
original cohort; inference conditional on templates and fixed temperatures.
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import csv,hashlib,json,pickle,runpy,sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
B=_paths.WORK/'reading'; V=_paths.WORK/'followup'; TASK=sys.argv[1] if len(sys.argv)==2 else None; assert TASK in ('SR','NR','TSR'); O=V/'E_B_reading_floor'/('raw_post_'+TASK+'_calrefs_v2'); SRC=_paths.code('master5_artifact_controls.py'); REF=B/'results/master4_reading.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(p)
def main():
 assert sha(SRC)=='cb981f4aff9e481cf26ed42fc867117aff6860eb806d32fca44ab80bb8831cc0'
 assert sha(REF)=='30a0bc71309243f7f5ace3c4f4a9be2b25270f6cf9d14b1e74e1950d6916b623'
 assert not O.exists(),f'Preserve existing {O}'
 O.mkdir(parents=True);os_chdir();ns=runpy.run_path(str(SRC));ref=json.loads(REF.read_text());taus=ns['TAUS'];seed=20261201;allrows=[];full={}
 def load(p,texts):
  with np.load(p) as d:
   F=d['frp'][:,:,2:].reshape(len(d['frp']),-1);E=d['et'][:,:8];K=[(texts[int(i)],int(j),str(w).lower()) for i,j,w in zip(d['sent'],d['widx'],d['word'])];eye=d['eye_r'] if 'eye_r' in d else None
  m={};dup=set()
  for i,k in enumerate(K):
   if k in m:dup.add(k)
   if np.isfinite(F[i]).all() and np.isfinite(E[i]).all() and any(c.isalpha() for c in k[2]):m[k]=i
  return F,{k:i for k,i in m.items() if k not in dup},eye
 def normalized(A):return ns['z'](A)
 def scores(Q,T,order,cols=None):
  if cols is not None: Q=Q[:,cols];T=T[:,cols]
  return np.concatenate([ns['corr'](Q[ids],T[ids]) for ids in order],axis=0)
 def stat(v,tau):
  v=np.asarray(v,np.float64);a=np.tile(np.arange(64),len(v)//64);right=v[np.arange(len(v)),a];ties=(v==right[:,None]).sum(1);top=((v>right[:,None]).sum(1)==0)/ties
  bits=6+(right/tau-logsumexp(v/tau,axis=1))/np.log(2);return float(bits.mean()),float(top.mean())
 def order(n):return np.random.default_rng(seed).permutation(n)[:n//64*64].reshape(-1,64)
 def cols(s,refs,eye):return (np.sort(np.argsort(np.mean([eye[t] for t in refs],axis=0))[:85])[:,None]*12+np.arange(12)).ravel()
 for ti,task in [(('SR','NR','TSR').index(TASK),TASK)]:
  paths=sorted((B/'frp_matched').glob(f'{task}_*.npz'));assert len(paths)>=12,(task,'two calibration subjects required')
  raw={};dec={};eye={};keys={}
  for p in paths[:12]:
   s=p.stem.split('_',1)[1];q=B/'frp_deconv_matched'/p.name
   with (B/'features'/f'{task}_{s}.pkl').open('rb') as f:texts=[x['text'] for x in pickle.load(f)]
   F,a,_=load(p,texts);G,b,eye[s]=load(q,texts);raw[s]=(F,a);dec[s]=(G,b);keys[s]=set(a)&set(b)
  subjects=list(raw)[:10];cal=list(raw)[10:];common=sorted(set.intersection(*(keys[s] for s in subjects)));assert len(common)==ref[task]['common_words_before_block_trim'];panel=order(len(common));assert len(panel)>=2
  def align(D,ss,kk):return {s:D[s][0][[D[s][1][k] for k in kk]] for s in ss}
  R=align(raw,subjects,common);D=align(dec,subjects,common)
  for kind,M in [('raw',R),('resid',D)]:
   x=ns['block_eval'](M,masks=eye if kind=='resid' else None);rr=ref[task][kind];assert x['subjects']==rr['subjects'] and x['queries']==rr['queries'];assert np.isclose(x['bits'],rr['bits'],atol=1e-6,rtol=0) and np.isclose(x['top1'],rr['top1'],atol=1e-10,rtol=0)
   print('BASELINE PASS',task,kind,x['bits'],x['top1'],flush=True)
  # Temperature chosen only from extra subjects' query scores. Same 9 template
  # count; fixed reference cohort (conditional, not disjoint reference data).
  refs=subjects[:9];tau={};cal_info={}
  for kind,source in [('raw',raw),('resid',dec)]:
   vs=[];counts={}
   for s in cal:
    kk=sorted(set.intersection(*(keys[t] for t in refs+[s])));print('CALIBRATION KEYS',task,s,len(kk),flush=True);assert len(kk)>=128,(task,s,'calibration keys');od=order(len(kk));A=align(source,refs+[s],kk);A={k:normalized(v) for k,v in A.items()};T=sum(A[t] for t in refs)/9;v=scores(A[s],T,od,cols(s,refs,eye) if kind=='resid' else None);vs.append(v);counts[s]=len(v)
   cal_scores=np.array([[stat(v,t)[0] for t in taus] for v in vs]);best=int(np.argmax(cal_scores.mean(0)));tau[kind]=float(taus[best]);cal_info[kind]={'queries':counts,'tau':tau[kind],'scores_by_tau':cal_scores.tolist()}
  def eval_fixed(M,kind):
   A={s:normalized(M[s]) for s in subjects};total=sum(A.values());out=[]
   for s in subjects:
    refs2=[t for t in subjects if t!=s];v=scores(A[s],(total-A[s])/9,panel,cols(s,refs2,eye) if kind=='resid' else None);out.append(stat(v,tau[kind]))
   return np.array(out)
  observed={'raw':eval_fixed(R,'raw'),'resid':eval_fixed(D,'resid')};words=np.array([k[2] for k in common]);n=len(words);maxgroup=np.unique(words,return_counts=True)[1].max();assert 2*maxgroup<=n
  vals={'raw':[],'resid':[]};maps={}
  for rep in range(20):
   donors={}
   for i,s in enumerate(subjects):
    rng=np.random.default_rng(np.random.SeedSequence([20261215,rep,i,ti]));o=rng.permutation(n);o=o[np.argsort(words[o],kind='stable')];shift=int(rng.integers(maxgroup,n-maxgroup+1));idx=np.empty(n,int);idx[o]=np.roll(o,shift);assert len(np.unique(idx))==n and np.all(words[idx]!=words);donors[s]=idx;maps[f'{rep}_{s}']=idx
   vals['raw'].append(eval_fixed({s:R[s][donors[s]] for s in subjects},'raw'));vals['resid'].append(eval_fixed({s:D[s][donors[s]] for s in subjects},'resid'));print('SHUFFLE',task,rep+1,'/20',flush=True)
  np.savez_compressed(O/f'{task}_donor_maps.npz',**maps);dump(O/f'{task}_common_keys.json',common)
  info={'subjects':subjects,'calibration_query_subjects':cal,'calibration_reference_subjects':refs,'calibration':cal_info,'queries':len(panel)*64*10,'common_words':len(common),'candidate_count':64,'chance':1/64,'metrics':{}}
  ix=np.random.default_rng(seed).integers(0,10,(5000,10))
  for kind in vals:
   A=np.array(vals[kind]);delta=observed[kind]-A.mean(0);info['metrics'][kind]={'observed_subject_scores':observed[kind].tolist(),'null_subject_scores':A.tolist()}
   for j,m in enumerate(('bits','top1')):
    ob=float(observed[kind][:,j].mean());nn=A[:,:,j].mean(1);dd=delta[:,j];row={'task':task,'condition':'raw_shuffle' if kind=='raw' else 'post_deconv_shuffle','metric':m,'observed':ob,'null_mean':float(nn.mean()),'observed_minus_null':float(dd.mean()),'ci_low':float(np.quantile(dd[ix].mean(1),.025)),'ci_high':float(np.quantile(dd[ix].mean(1),.975)),'donor_tail_p_diagnostic':float((1+(nn>=ob).sum())/21),'tau':tau[kind],'repeats':20};allrows.append(row)
  full[task]=info;dump(O/f'{task}_summary.json',info)
 with (O/'results.csv').open('x') as f:w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
 dump(O/'summary.json',{'status':'PARTIAL','tasks':full,'rows':allrows,'pre_deconvolution':'BLOCKED: epoch donor mapping cannot be globally applied to overlapping continuous EEG without a new null specification','inference':'Fixed templates and independent calibration query subjects; calibration references overlap evaluation cohort; subject bootstrap conditional on donor ensemble; restricted derangements not an exact permutation test.','source_sha256':sha(SRC),'reference_sha256':sha(REF),'code_sha256':sha(Path(__file__))})
 (O/'RAW_POST_COMPLETE').write_text('20 repeats, 2 conditions; pre-deconvolution NOT complete\n')
def os_chdir():
 import os
 os.chdir(B)
if __name__=='__main__':main()
