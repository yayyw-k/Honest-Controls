"""R11–R13: exact-source wrappers, no writes to historical results."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import argparse, hashlib, json, csv, sys, os, shutil
from pathlib import Path
import numpy as np
H=_paths.WORK; O=H/'followup'; ROOT=H/'reading'; HASH=json.loads(_paths.HASHES.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source(key):
 p=_paths.REPO/HASH[key]['source']; assert sha(p)==HASH[key]['sha256'],f'Source mismatch: {p}';return p

def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2,allow_nan=False));t.replace(p)
def interval(v,seed=20261213):
 v=np.array(v,float); ix=np.random.default_rng(seed).integers(0,len(v),(5000,len(v)));return [float(x) for x in np.quantile(v[ix].mean(1),[.025,.975])]
def r11():
 import pandas as pd
 out=O/'R11';out.mkdir(parents=True,exist_ok=True); sys.path.insert(0,str(_paths.code('frp_probes.py').parent)); source('frp'); rows=[]
 # Execute original script with only export hooks and output destination replaced.
 for key,filename in [('probe','matched_information_budget.csv'),('probe_extended','matched_information_budget_extended.csv')]:
  p=source(key); s=p.read_text(); old='bits = nce_bits(sims)'; assert s.count(old)==1
  s=s.replace(old,'''bits = nce_bits(sims)
        save_query(audit,kind,used,sims,hits,refs)''')
  old=f'ROOT / "results/{filename}"';assert s.count(old)==1;s=s.replace(old,f'Path({str(out/filename)!r})')
  def save_query(audit,kind,used,sims,hits,refs):
   nonlocal rows
   assert len(used)==len(sims)==len(hits); tag=f'{key}_{audit}_{kind}'; ss=np.stack([v for v,a in sims]); a=np.array([a for v,a in sims]); np.savez_compressed(out/f'{tag}.npz',subject=np.array([u[0] for u in used]),reference=np.array([u[1] for u in used]),scores=ss,target=a,top1=hits,candidates=np.array(refs));
   # Crossed subject/sentence bootstrap on fixed scores (not template-recomputed).
   su,si=np.unique([u[0] for u in used],return_inverse=True); re,ri=np.unique([u[1] for u in used],return_inverse=True); rng=np.random.default_rng(20261213); z=np.array(hits,float); boot=[]
   for _ in range(5000):
    w=np.bincount(rng.integers(0,len(su),len(su)),minlength=len(su))[si]*np.bincount(rng.integers(0,len(re),len(re)),minlength=len(re))[ri]
    if w.sum():boot.append(float(w@z/w.sum()))
   rows.append({'source':key,'audit':audit,'input':kind,'n':len(z),'K':len(refs),'top1':float(z.mean()),'ci95_conditional':np.quantile(boot,[.025,.975]).tolist()})
  exec(compile(s,str(p),'exec'),{'__file__':str(p),'__name__':'__main__','save_query':save_query})
  old=ROOT/'results'/filename; assert old.is_file(),f'Missing original table {old}'
  a=pd.read_csv(old);b=pd.read_csv(out/filename); cols=['audit','input','candidates','probe_queries','model_queries','probe_top1_pct','probe_bits_per_sentence']; a=a[cols].sort_values(cols[:2]).reset_index(drop=True);b=b[cols].sort_values(cols[:2]).reset_index(drop=True); assert a[cols[:2]].equals(b[cols[:2]]); assert np.allclose(a[cols[2:]],b[cols[2:]],rtol=1e-6,atol=1e-8),'R11 historical table mismatch'
 write(out/'summary.json',{'rows':rows,'note':'Conditional CI for original transductive probe; bits retain original evaluation-tuned tau and are not MI.'})
def r12(task,rep):
 out=O/'R12'/task/f'rep_{rep:02d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'summary.json').exists():return
 p=source('frp');sys.path.insert(0,str(p.parent));s=p.read_text();old='abs(hash(subj)) % 2**32';assert s.count(old)==1;s=s.replace(old,f'int.from_bytes(__import__("hashlib").sha256(repr(({20261213+rep},task,subj)).encode()).digest()[:8],"little")')
 ns={'__file__':str(p),'__name__':'reviewed_frp'};exec(compile(s,str(p),'exec'),ns)
 X,E,sub,sent,widx,Y=ns['load'](task,'frp_deconv',-20);res=ns['xword'](X,E,sub,sent,widx);write(out/'summary.json',{'task':task,'repeat':rep,'seed':20261213+rep,'n':len(X),'subjects':sorted(set(sub)),'source_sha256':sha(p),'xword':res})
def r12_aggregate():
 result={}
 for task in ['SR','NR','TSR']:
  ds=[json.loads((O/'R12'/task/f'rep_{r:02d}/summary.json').read_text()) for r in range(20)];assert len(set(x['n'] for x in ds))==1;v=[x['xword']['EEG']['bits_per_word'] for x in ds];result[task]={'n_draws':20,'mean_bits':float(np.mean(v)),'sd_across_draws':float(np.std(v,ddof=1)),'ci95_mean_conditional':interval(v),'draws':v,'note':'Random-channel draw variability conditional on existing FRP data; not participant-level uncertainty.'}
 write(O/'R12/summary.json',result)
def r13(task):
 # Exact #4 master4_reading output found in archived master5_artifact_controls source.
 out=O/'R13'/task;out.mkdir(parents=True,exist_ok=True)
 source('master4'); p=ROOT/'results/master4_reading.json'; d=json.loads(p.read_text()); m=d['method']; assert m['candidates']==64 and m['templates']==9 and m['window_ms']==[0,600] and m['frequency_hz']==[.5,15]; assert 'deconvolution' in m['residual'] and '85-channel' in m['residual']
 q=d[task]; rows=[]; subs=None
 for condition in ('raw','eye_tracking','resid'):
  x=q[condition]; ids=x['subjects']; assert len(ids)==10 and set(ids)==set(x['subject_bits']); assert subs is None or ids==subs;subs=ids
  v=np.array([x['subject_bits'][u] for u in ids]); ci=interval(v,20261201); assert np.allclose(v.mean(),x['bits'],atol=1e-10) and np.allclose(ci,x['ci95'],atol=1e-10),'Historical #4 CI mismatch'
  rows.append({'condition':condition,'bits':float(v.mean()),'ci95_conditional':ci,'tau_by_eval_fold':x['tau_by_eval_fold'],'n_subjects':10,'queries':x['queries']})
 write(out/'summary.json',{'task':task,'rows':rows,'primary_corrected_condition':'resid','method':m,'source_path':str(p),'source_sha256':sha(p),'limitations':'The historical #4 correction is deconvolution plus shared ocular channel mask; not a newly estimated leakage-subtracted score. Confirm the intended draft table uses this exact definition.'});shutil.copy2(p,out/'master4_reading_reference.json')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['R11','R12','R12_aggregate','R13']);p.add_argument('--task',choices=['SR','NR','TSR'],default='SR');p.add_argument('--rep',type=int,default=0);a=p.parse_args(); {'R11':lambda:r11(),'R12':lambda:r12(a.task,a.rep),'R12_aggregate':r12_aggregate,'R13':lambda:r13(a.task)}[a.stage]()
