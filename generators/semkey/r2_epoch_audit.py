"""Export actual historical epoch-0 evidence and scalar histories. Never fabricate a checkpoint."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import csv,json,hashlib
from pathlib import Path
H=_paths.WORK;A=H/'semkey/audit_pipeline';O=H/'followup/R2/epoch_audit';O.mkdir(parents=True,exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
rows=[]; files=[]; errors=[]
for stage in ['stage1','stage2']:
 root=A/stage
 for p in sorted(root.rglob('events.out.tfevents.*')):
  try:
   acc=EventAccumulator(str(p),size_guidance={'scalars':0});acc.Reload();tags=acc.Tags().get('scalars',[])
   for tag in tags:
    for v in acc.Scalars(tag):rows.append({'stage':stage,'event_file':str(p),'tag':tag,'step':v.step,'value':v.value,'wall_time':v.wall_time})
   files.append({'path':str(p),'sha256':sha(p),'scalar_tags':tags})
  except Exception as e:errors.append({'path':str(p),'error':repr(e)})
with (O/'all_scalars.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['stage','event_file','tag','step','value','wall_time']);w.writeheader();w.writerows(rows)
# Preserve actual logged steps; do not relabel steps as epochs without a proven epoch mapping.
import torch, re, shutil
ck=[];epochcsv=[]
for stage in ['stage1','stage2']:
 for p in sorted((A/stage).rglob('*')):
  if not p.is_file():continue
  if p.suffix=='.csv' and re.search(r'epoch[_=-]?0(?:\D|$)',p.stem,re.I):
   dest=O/(stage+'_'+hashlib.sha256(str(p).encode()).hexdigest()[:10]+'_'+p.name);shutil.copy2(p,dest);epochcsv.append({'original':str(p),'file':dest.name,'sha256':sha(p)})
  if p.suffix not in ('.pt','.ckpt','.pth'):continue
  if not (re.search(r'epoch[_=-]?0(?:\D|$)',p.stem,re.I) or p.name in ('best_loss.pt','last.pt')):continue
  try:
   # Only trusted local original checkpoints.
   state=torch.load(p,map_location='cpu',weights_only=True);ep=state.get('epoch');del state
   if ep is not None and int(ep)==0:ck.append({'stage':stage,'path':str(p),'epoch':0,'sha256':sha(p)})
  except Exception as e:errors.append({'path':str(p),'error':repr(e)})
report={'scalar_records':len(rows),'event_files':files,'epoch0_checkpoints':ck,'epoch0_csv':epochcsv,'errors':errors,'note':'Only verified historical checkpoint metadata; no retraining or inference substitution. Scalar steps are original logged steps.'}
(O/'summary.json').write_text(json.dumps(report,indent=2))
if not rows or not any(x['stage']=='stage2' for x in ck):raise SystemExit(2)
