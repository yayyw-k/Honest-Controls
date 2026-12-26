"""Y2: noise-retrained SpikeGPT-EEG2Text, 2x2 (train input x test input), fixed saved test noise.
Actions:
  train <out> <seed>   train run2_film_only with --eeg-mode noise (original noise implementation), new ckpt dir
  eval  <out> <seeds>  evaluate EEG-trained shared checkpoint and noise-trained checkpoint(s) on real EEG and on
                       one fixed, saved test-noise tensor set; paired crossed bootstrap on the 1,061 eligible rows
Noise definition is the ORIGINAL dataset.py noise mode: torch.randn(eeg.shape) * eeg_mask (standard normal in the
normalized input space, padding 0). Test noise uses one generator per position: seed = 20261220 + position.
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import csv, gc, hashlib, json, os, random, subprocess, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import ee_original as ee
H=_paths.WORK
PRIOR=H/'stage/EE_shared_audit_1217_20261217_153319_mDM4iL'
X5=H/'followup/E_E_trap1/X5_maps20_1217_v2'
MET=ee.METRICS
DELTA=0.73
NOISE_BASE=20261220
BOOT_SEED=20261220

def dump(p,d):ee.dump(p,d)
def readcsv(p):
 with Path(p).open(newline='') as f:return list(csv.DictReader(f))

# ---------- corpus metrics from sufficient statistics (verbatim from X5) ----------
def sufficient(pred,ref):
 from collections import Counter
 from rouge_score import rouge_scorer
 import jiwer
 sc=rouge_scorer.RougeScorer(['rouge1'],use_stemmer=True);out=[]
 for p,r in zip(pred,ref):
  a=p.lower().split();b=r.lower().split();num=[];den=[]
  for k in range(1,5):
   ca=Counter(tuple(a[i:i+k]) for i in range(len(a)-k+1));cb=Counter(tuple(b[i:i+k]) for i in range(len(b)-k+1))
   num.append(sum((ca&cb).values()));den.append(max(1,sum(ca.values())))
  ro=sc.score(r,p)['rouge1'];w=jiwer.process_words(r,p if p.strip() else '<empty>')
  out.append([*num,*den,len(a),len(b),ro.precision,ro.recall,ro.fmeasure,w.substitutions+w.deletions+w.insertions,w.hits+w.substitutions+w.deletions,1])
 return np.asarray(out,float)
def metric(t):
 num=t[...,:4];den=t[...,4:8];cl=t[...,8];rl=t[...,9];pr=np.where(num>0,num,.1)/np.maximum(1,den);bp=np.exp(np.minimum(0,1-rl/np.maximum(cl,1)))
 b=np.stack([100*bp*np.exp(np.log(pr[...,:k]).mean(-1))*(num[...,0]>0) for k in range(1,5)],-1)
 return np.concatenate([b,100*t[...,10:13]/t[...,15:16],100*t[...,13:14]/np.maximum(1,t[...,14:15])],-1)

def classify(c1,c2,d=DELTA):
 """Pre-fixed Y2 decision rule (revised plan, 2026-12-20). c1, c2 = (lo, hi) BLEU-1 CIs, TF OFF."""
 if -d<=c1[0] and c1[1]<=d:
  return 'near','Noise-trained model scores within delta of the EEG model; supports a contribution of train/test distribution mismatch to the test-time noise gap (not a causal confirmation).'
 if c1[1]< -d and c2[0]> d:
  return 'partial','Distribution mismatch explains part, but not all, of the gap.'
 if -d<=c2[0] and c2[1]<=d:
  return 'not_mismatch','The noise gap is not explained by distribution mismatch alone.'
 return 'not_resolved','Intervals straddle the delta boundary; report effect sizes and intervals only.'

# ---------- training ----------
def train(out,seed):
 import yaml
 cfg=yaml.safe_load(ee.CFG.read_text())
 cfg['project']['seed']=int(seed)
 tdir=out/f'train_seed{seed}';assert not tdir.exists(),tdir;tdir.mkdir(parents=True)
 cfg['project']['output_dir']=str(tdir/'results');cfg['project']['ckpt_dir']=str(tdir/'checkpoints')
 cp=tdir/'run2_film_only_noise.yaml';cp.write_text(yaml.safe_dump(cfg,sort_keys=False))
 os.chdir(ee.ROOT)
 for rel,digest in ee.EXPECTED.items():assert ee.sha(ee.ROOT/rel)==digest,('source changed',rel)
 dump(tdir/'train_design.json',dict(eeg_mode='noise',seed=int(seed),noise='original dataset.py noise mode: torch.randn(eeg.shape)*mask; training noise drawn by the original sequential generator (noise_seed = project seed)',
   config_changes={'project.output_dir':str(tdir/'results'),'project.ckpt_dir':str(tdir/'checkpoints'),'project.seed':int(seed)},
   base_config_sha256=ee.sha(ee.CFG),train_source_sha256=ee.sha(ee.ROOT/'src/train.py'),dataset_source_sha256=ee.sha(ee.ROOT/'src/data/dataset.py'),
   selection='best dev loss across epochs (original train.py rule; same as shared EEG checkpoint)'))
 r=subprocess.run([sys.executable,'-u','-m','src.train','--config',str(cp),'--eeg-mode','noise'],cwd=ee.ROOT)
 assert r.returncode==0,'training failed'
 ck=tdir/'checkpoints'/'best_train-noise.pt';assert ck.is_file(),ck
 (tdir/'COMPLETE').write_text('TRAINED\n')

# ---------- evaluation ----------
def evaluate(out,seeds):
 import torch,yaml
 from torch.utils.data import DataLoader,Dataset
 assert torch.cuda.is_available() and torch.cuda.device_count()==1
 os.chdir(ee.ROOT);sys.path.insert(0,str(ee.ROOT))
 for rel,digest in ee.EXPECTED.items():assert ee.sha(ee.ROOT/rel)==digest,('source changed',rel)
 from src import eval as ev
 from src.data import dataset as dsmod
 from src.models.eeg2text_spikegpt import EEG2TextSpikeGPT
 cfg=yaml.safe_load(ee.CFG.read_text());sg=cfg['model']['spikegpt'];enc=cfg['model']['eeg_encoder'];ec=cfg['eval']
 random.seed(312);np.random.seed(312);torch.manual_seed(312);torch.cuda.manual_seed_all(312)
 tok=dsmod.load_tokenizer(sg['tokenizer'])
 loaders=dsmod.build_dataloaders(cfg,tok,eeg_mode='eeg');assert {k:len(v.dataset) for k,v in loaders.items()}==ee.EXPECTED_COUNTS
 real=loaders['test'].dataset;del loaders;gc.collect()
 meta=ee.trace_metadata(real,cfg,dsmod);refs=[m['target'] for m in meta]
 prior=readcsv(PRIOR/'matched_manifest.csv');assert len(prior)==1421
 for r,m in zip(prior,meta):assert all(str(m[k])==r[k] for k in m),(r,m)
 e=[int(r['position']) for r in prior if r['eligible']=='1'];assert len(e)==1061
 er=[refs[i] for i in e]

 class FixedNoise(Dataset):
  def __init__(self,real):self.real=real
  def __len__(self):return len(self.real)
  def __getitem__(self,i):
   s=self.real[i];g=torch.Generator().manual_seed(NOISE_BASE+i)
   return {**s,'eeg':torch.randn(s['eeg'].shape,generator=g)*s['eeg_mask'].unsqueeze(-1)}
 fixed=FixedNoise(real)
 noise_path=out/'test_noise.pt'
 stack=torch.stack([fixed[i]['eeg'] for i in range(len(fixed))])
 torch.save(stack,noise_path)
 noise_hash=hashlib.sha256(stack.numpy().astype('<f4').tobytes()).hexdigest()
 again=torch.stack([fixed[i]['eeg'] for i in range(len(fixed))]);assert torch.equal(stack,again),'test noise not deterministic'
 del stack,again;gc.collect()

 def load(path,mode,check_shared=False):
  ck=torch.load(path,map_location='cpu',weights_only=True);assert ck['eeg_mode']==mode,(path,ck['eeg_mode'])
  old=ck['config']
  for key in ('task_combo','eeg_dim','split','max_eeg_len','max_text_len','eeg_norm'):assert old['data'][key]==cfg['data'][key],key
  for key in ('eeg_encoder','conditioning','film'):assert old['model'][key]==cfg['model'][key],key
  if check_shared:ee.compatible(cfg,old);assert int(ck['epoch'])==1
  m=EEG2TextSpikeGPT(spikegpt_ckpt=sg['weights'],eeg_dim=cfg['data']['eeg_dim'],ctx_len=sg['ctx_len'],mte_layers=enc['n_layer'],mte_heads=enc['n_head'],mte_d_ff=enc['d_ff'],use_film=True,device=cfg['train']['device'],verbose=False)
  m.load_state_dict(ck['model'],strict=True);info=dict(path=str(path),sha256=ee.sha(path),epoch=int(ck['epoch']),dev_loss=float(ck['dev_loss']),eeg_mode=ck['eeg_mode'],seed=int(old['project']['seed']));del ck;return m,info
 def run(model,ds,tf):
  loader=DataLoader(ds,batch_size=cfg['train']['batch_size'],shuffle=False,collate_fn=dsmod.collate_fn,num_workers=4,pin_memory=True)
  m,p,r=ev.run_scenario(model,loader,tok,teacher_forcing=tf,beam_size=ec['beam_size'],max_len=cfg['data']['max_text_len'],rep_pen=ec['repetition_penalty'],no_repeat=ec['no_repeat_ngram_size'])
  assert r==refs and len(p)==1421;return p

 models={'eeg':ee.CK}
 for s in seeds:models[f'noise{s}']=out/f'train_seed{s}'/'checkpoints'/'best_train-noise.pt'
 infos={};preds={}
 for name,path in models.items():
  model,info=load(path,'eeg' if name=='eeg' else 'noise',check_shared=(name=='eeg'));infos[name]=info
  for test,ds in (('eeg',real),('noise',fixed)):
   for tf in (False,True):
    tag=f'train-{name}_test-{test}_TF_'+('ON' if tf else 'OFF')
    p=run(model,ds,tf);preds[name,test,tf]=p
    ee.save_csv(out/(tag+'_predictions.csv'),[{'position':i,'target':refs[i],'prediction':p[i]} for i in range(1421)])
    print('FINISHED',tag,flush=True)
  del model;gc.collect();torch.cuda.empty_cache()

 # Reproduction check of the reused EEG-model cells against the archived shared-checkpoint run.
 repro={}
 for tf in (False,True):
  old=[r['prediction'] for r in readcsv(PRIOR/('eeg_TF_'+('ON' if tf else 'OFF')+'_predictions.csv'))]
  repro['TF_'+('ON' if tf else 'OFF')]=dict(identical_fraction_all=float(np.mean([a==b for a,b in zip(old,preds['eeg','eeg',tf])])),
     identical_fraction_eligible=float(np.mean([old[i]==preds['eeg','eeg',tf][i] for i in e])))
 old_noise={tf:[r['prediction'] for r in readcsv(PRIOR/('noise_TF_'+('ON' if tf else 'OFF')+'_predictions.csv'))] for tf in (False,True)}

 # Paired crossed bootstrap (subject x normalized reference), same weights for all cells; corpus recomputed.
 subjects,si=np.unique([meta[i]['subject'] for i in e],return_inverse=True)
 references,ri=np.unique([ee.norm(r) for r in er],return_inverse=True)
 rng=np.random.default_rng(BOOT_SEED);W=[]
 while len(W)<5000:
  w=np.bincount(rng.integers(len(subjects),size=len(subjects)),minlength=len(subjects))[si]*np.bincount(rng.integers(len(references),size=len(references)),minlength=len(references))[ri]
  if w.sum():W.append(w)
 W=np.asarray(W,float)
 rows=[];contrasts=[];decisions={}
 for tf in (False,True):
  S={k:sufficient([v[i] for i in e],er) for k,v in preds.items() if k[2]==tf}
  S['eeg_oldnoise']=sufficient([old_noise[tf][i] for i in e],er)
  for k,z in S.items():
   m=metric(z.sum(0));name=k if isinstance(k,str) else f'train-{k[0]}_test-{k[1]}'
   rows.append(dict(cell=name,teacher_forcing=tf,n=len(e),**{MET[j]:float(m[j]) for j in range(len(MET))}))
  for s in seeds:
   n=f'noise{s}'
   defs={'c1_noiseTrain_noiseTest_minus_eegTrain_eegTest':((n,'noise',tf),('eeg','eeg',tf)),
         'c2_noiseTrain_noiseTest_minus_eegTrain_noiseTest':((n,'noise',tf),('eeg','noise',tf)),
         'c3_noiseTrain_eegTest_minus_noiseTrain_noiseTest':((n,'eeg',tf),(n,'noise',tf))}
   cis={}
   for label,(a,b) in defs.items():
    point=metric(S[a].sum(0))-metric(S[b].sum(0))
    boot=np.concatenate([metric(ww@S[a])-metric(ww@S[b]) for ww in np.array_split(W,50)],0)
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    cis[label]=(float(lo[0]),float(hi[0]))
    for j,k in enumerate(MET):
     contrasts.append(dict(noise_seed=s,teacher_forcing=tf,contrast=label,metric=k,mean=float(point[j]),ci_low=float(lo[j]),ci_high=float(hi[j])))
   if not tf:
    code,text=classify(cis['c1_noiseTrain_noiseTest_minus_eegTrain_eegTest'],cis['c2_noiseTrain_noiseTest_minus_eegTrain_noiseTest'])
    decisions[str(s)]=dict(decision=code,wording=text,delta_bleu1=DELTA,c1_ci=cis['c1_noiseTrain_noiseTest_minus_eegTrain_eegTest'],c2_ci=cis['c2_noiseTrain_noiseTest_minus_eegTrain_noiseTest'],c3_ci=cis['c3_noiseTrain_eegTest_minus_noiseTrain_noiseTest'],scope='TF OFF, eligible 1061, BLEU-1, conditional on checkpoints and fixed test noise')
 for fn,ls in (('results.csv',rows),('contrasts.csv',contrasts)):
  with (out/fn).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(ls[0]));w.writeheader();w.writerows(ls)
 x5=json.loads((X5/'summary.json').read_text()) if (X5/'summary.json').is_file() else None
 dump(out/'summary.json',dict(cells=rows,contrasts=contrasts,decisions=decisions,checkpoints=infos,reproduction_vs_archived_shared_eval=repro,
   test_noise=dict(path=str(noise_path),sha256_float32_le=noise_hash,file_sha256=ee.sha(noise_path),definition='torch.randn(eeg.shape, generator seeded NOISE_BASE+position) * eeg_mask',noise_base=NOISE_BASE),
   archived_noise_note='eeg_oldnoise = EEG model on the archived original noise run (0.32 on eligible); 2x2 uses the fixed saved noise',
   x5_shuffle_reference=(x5['results']['False']['BLEU-1'] if x5 else None),
   bootstrap=dict(draws=5000,seed=BOOT_SEED,unit='subject multiplicity x normalized reference multiplicity; same weights in all cells; corpus metrics recomputed'),
   scientific_validation='PENDING',note='Post hoc robustness (Y2). One noise-training seed unless stated. Retraining also changes optimization; no causal confirmation.'))
 (out/'COMPLETE').write_text('Y2 complete\n')

if __name__=='__main__':
 act=sys.argv[1];out=Path(sys.argv[2])
 if act=='train':train(out,int(sys.argv[3]))
 elif act=='eval':evaluate(out,[int(s) for s in sys.argv[3].split(',')])
 else:raise ValueError(act)
