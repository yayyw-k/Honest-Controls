"""Replay check. SR must equal the stored Y5 / Y9 records; writes replay.json and exits 1 otherwise."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3])); import paths as _paths
import csv,json,sys
from pathlib import Path
import numpy as np
D=_paths.WORK/'followup/injection_NR_TSR';R=_paths.WORK/'followup/E_B_reading_floor';out={}
rd=lambda p:list(csv.DictReader(open(p)))
a,b=np.load(D/'runs/Y5_SR/query_deltas.npz'),np.load(R/'time_oracle_1220/query_deltas.npz')
ks=[k for k in b.files if k=='natural' or k.startswith('shared')];assert len(ks)==13
out['Y5_SR_query_level_max_gap']=max(float(np.abs(a[k]-b[k]).max()) for k in ks)
old={(r['kind'],r['rho']):r for r in rd(R/'time_oracle_1220/contrasts.csv')};new=rd(D/'runs/Y5_SR/contrasts.csv');assert len(new)==5
out['Y5_SR_contrast_max_gap']=max(abs(float(r[c])-float(old[r['kind'],r['rho']][c])) for r in new for c in ('mean','ci_low','ci_high'))
f='SR_20261222_0.001_delta.npz';out['Y9_SR_seed20261222_dose0.1%_query_level_max_gap']=float(np.abs(np.load(D/'runs/Y9_SR_check'/f)['delta']-np.load(R/'deconv_null_Y9'/f)['delta']).max())
out['pass']=all(v<=1e-9 for v in out.values());(D/'replay.json').write_text(json.dumps(out,indent=1)+'\n');print(out);sys.exit(not out['pass'])
