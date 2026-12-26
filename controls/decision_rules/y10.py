import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import csv, json, hashlib, datetime, shutil, zipfile
from pathlib import Path
from scipy.stats import binomtest
H=_paths.WORK; SRC=H/'followup/R1/shared'; OUT=H/'followup/R1_rules_Y10'
RHO=(0.,.001,.003,.01,.03)
RULES=[(m,'detected_subject_boot') for m in ('ZA_channel_mean_delta','ZA_delta_r2','ZA_perp_channel_mean_delta','ZA_perp_delta_r2','raw_subtract_cal','raw_subtract_fixed','floor_cal','floor_fixed')]+[(m,'detected_mc') for m in ('floor_cal','floor_fixed')]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def main():
 assert not OUT.exists() and not (H/'Y10_results.zip').exists()
 assert SRC.is_dir()
 OUT.mkdir()
 write(OUT/'design.json',dict(post_hoc=True,frozen_at=datetime.datetime.now().astimezone().isoformat(),source=str(SRC),null_reps=list(range(150)),positive_reps=list(range(50)),rhos=RHO,rules=RULES,alpha=.05,interval='two-sided exact 95% Clopper-Pearson on binomial count, conditional on fixed EEG cohort',decision='reuse saved original subject bootstrap and Monte Carlo booleans; MC p<=.05, do not rerun simulations or change threshold',duplicates='require identical content if repeated ID',nominal_alpha_note='subject bootstrap original one-sided 95% lower bound (5th percentile) >0; nominal one-sided alpha 0.05',script_sha256=sha(Path(__file__))))
 shutil.copy2(__file__,OUT/'y10.py')
 ds={}; manifest=[]; canonical=None
 for p in sorted(SRC.glob('shard_*/repeat_*.json')):
  idx=int(p.stem.split('_')[-1])
  if idx>=150:continue
  dp=p.parent/'design.json'; x=read(p);assert idx==x['repeat'] and x['design_hash']==sha(dp),p
  d=read(dp);assert d['stage']=='R1' and d['variant']=='shared' and d['start']<=idx<d['stop'] and tuple(d['rho'])==RHO
  cfg={k:v for k,v in d.items() if k not in ('start','stop')}
  if canonical is None:canonical=cfg
  original_hashes = canonical['source_hashes']
  current_hashes = cfg['source_hashes']
  assert set(original_hashes) == set(current_hashes)
  changed = {
      k for k in original_hashes
      if original_hashes[k] != current_hashes[k]
  }
  assert changed <= {'r2_epoch_audit.py'}, changed
  for k in changed:
      assert original_hashes[k] == 'ddaf588f2b3c69ec6e89908d2023dcf84d01a6985b386d509f6e73b63e5d57b1'
      assert current_hashes[k] == '5762f3c68aae2d79646b36f362a60c2cea0b3bc72bbb589e332f085cd88a028e'
  cfg = dict(cfg)
  cfg['source_hashes'] = original_hashes
  assert canonical == cfg, ('inconsistent design', p)
  if idx in ds:assert x==ds[idx],('conflicting repeat',idx)
  ds[idx]=x;manifest.append(dict(repeat=idx,path=str(p),sha256=sha(p),design_sha256=sha(dp)))
 assert sorted(ds)==list(range(150)),('missing repeats',sorted(set(range(150))-set(ds)))
 write(OUT/'source_manifest.json',manifest)
 per=[];summary=[]
 for rho in RHO:
  n=150 if rho==0 else 50
  for method,rule in RULES:
   hits=[]
   for i in range(n):
    a=[r for r in ds[i]['rows'] if r['method']==method and float(r['rho'])==rho]
    assert len(a)==1,(i,method,rho)
    r=a[0];assert isinstance(r[rule],bool)
    if rule=='detected_mc':assert bool(r['p_mc']<=.05)==r[rule]
    hits.append(int(r[rule]));per.append(dict(repeat=i,rho=rho,method=method,rule=rule,detected=int(r[rule])))
   k=sum(hits);ci=binomtest(k,n).proportion_ci(confidence_level=.95,method='exact')
   summary.append(dict(rho=rho,method=method,rule=rule,n=n,detected=k,rate=k/n,ci_low=float(ci.low),ci_high=float(ci.high),nominal_alpha=.05,empirical_at_or_below_alpha=(k/n<=.05) if rho==0 else 'NA'))
 def emit(file,rows):
  with (OUT/file).open('x') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 emit('results.csv',summary);emit('per_repeat_decisions.csv',per)
 write(OUT/'COMPLETE.json',dict(execution_status='COMPLETE',rules=10,null=150,positive_per_dose=50,scientific_validation='PENDING'))
 with zipfile.ZipFile(H/'Y10_results.zip','x',zipfile.ZIP_DEFLATED) as z:
  for p in OUT.iterdir():
   if p.is_file():z.write(p,p.name)
 for r in summary:
  if r['rho']==0: print(r,flush=True)
 print('Y10 COMPLETE',flush=True)
if __name__=='__main__':main()
