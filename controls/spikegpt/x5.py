"""X5 later-stage worker. Same checkpoint and exact original donor algorithm.
No noise-training or historical reproduction claim. Reuse 20261217 map verbatim.
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import argparse,csv,gc,hashlib,json,os,random,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch,yaml
from torch.utils.data import DataLoader
import ee_original as ee
from decision import POLICY,POLICY_HASH,classify
H=_paths.WORK;HERE=Path(__file__).resolve().parent
PRIOR=H/'stage/EE_shared_audit_1217_20261217_153319_mDM4iL'
O=H/'followup/E_E_trap1/X5_maps20_1217_v2'
MET=ee.METRICS
SEEDS=list(range(20261217,20261237))
def readcsv(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def dump(p,d):ee.dump(p,d)
def donor(meta,seed):
 # Verbatim algorithm from archived ee_runner, only RNG seed parameterized.
 groups=defaultdict(list)
 for m in meta:groups[(m['task'],m['subject'],m['eeg_len'])].append(m['position'])
 rng=np.random.default_rng(seed);p=np.arange(len(meta));eligible=[]
 for key,g in sorted(groups.items()):
  blocks=defaultdict(list)
  for i in g:blocks[ee.norm(meta[i]['target'])].append(i)
  mx=max(map(len,blocks.values()))
  if len(g)<2 or mx*2>len(g):continue
  b=list(blocks.values());rng.shuffle(b)
  for x in b:rng.shuffle(x)
  a=np.array([i for x in b for i in x]);shift=int(rng.integers(mx,len(a)-mx+1));p[a]=np.roll(a,shift);eligible.extend(map(int,a))
 eligible=sorted(eligible);assert len(set(p.tolist()))==len(meta)
 for i in eligible:
  j=int(p[i]);a,b=meta[i],meta[j];assert i!=j and ee.norm(a['target'])!=ee.norm(b['target']) and (a['task'],a['subject'],a['eeg_len'])==(b['task'],b['subject'],b['eeg_len'])
 assert sorted(np.flatnonzero(p!=np.arange(len(meta))).tolist())==eligible
 return p,eligible
def sufficient(pred,ref):
 # Corpus BLEU1--4 using original NLTK clipped counts, ROUGE1 and WER.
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
def predict(model,tok,ev,dsmod,cfg,real,p,tf,refs):
 loader=DataLoader(ee.MatchedDataset(real,p),batch_size=cfg['train']['batch_size'],shuffle=False,collate_fn=dsmod.collate_fn,num_workers=4,pin_memory=True)
 ec=cfg['eval'];m,a,r=ev.run_scenario(model,loader,tok,teacher_forcing=tf,beam_size=ec['beam_size'],max_len=cfg['data']['max_text_len'],rep_pen=ec['repetition_penalty'],no_repeat=ec['no_repeat_ngram_size']);assert r==refs
 return a
def main():
 assert torch.cuda.is_available() and torch.cuda.device_count()==1
 assert not O.exists(),O
 O.mkdir(parents=True);dump(O/'frozen_decision.json',dict(policy=POLICY['X5'],policy_sha256=POLICY_HASH))
 frozen=json.loads((HERE/'ee_frozen_hashes.json').read_text())
 for n,v in frozen.items():assert ee.sha(PRIOR/n)==v,('prior archive differs',n)
 for k,v in json.loads((PRIOR/'source_hashes.json').read_text()).items():p=Path(k);assert p.stat().st_size==v['bytes'] and ee.sha(p)==v['sha256'],('source/checkpoint changed',k)
 os.chdir(ee.ROOT);sys.path.insert(0,str(ee.ROOT))
 from src import eval as ev
 from src.data import dataset as dsmod
 from src.models.eeg2text_spikegpt import EEG2TextSpikeGPT
 cfg=yaml.safe_load(ee.CFG.read_text());sg=cfg['model']['spikegpt'];enc=cfg['model']['eeg_encoder']
 random.seed(312);np.random.seed(312);torch.manual_seed(312);torch.cuda.manual_seed_all(312)
 ck=torch.load(ee.CK,map_location='cpu',weights_only=True);ee.compatible(cfg,ck['config']);assert ck['eeg_mode']=='eeg' and ck['epoch']==1
 model=EEG2TextSpikeGPT(spikegpt_ckpt=sg['weights'],eeg_dim=cfg['data']['eeg_dim'],ctx_len=sg['ctx_len'],mte_layers=enc['n_layer'],mte_heads=enc['n_head'],mte_d_ff=enc['d_ff'],use_film=True,device=cfg['train']['device'],verbose=False);model.load_state_dict(ck['model'],strict=True);del ck
 tok=dsmod.load_tokenizer(sg['tokenizer']);loaders=dsmod.build_dataloaders(cfg,tok,eeg_mode='eeg');assert {k:len(v.dataset) for k,v in loaders.items()}==ee.EXPECTED_COUNTS;real=loaders['test'].dataset;del loaders;gc.collect()
 meta=ee.trace_metadata(real,cfg,dsmod);refs=[m['target'] for m in meta];prior=readcsv(PRIOR/'matched_manifest.csv')
 assert len(meta)==len(prior)==1421
 for r,m in zip(prior,meta):
  assert all(str(m[k])==r[k] for k in m),(r,m)
 maps={s:donor(meta,s) for s in SEEDS};p,e=maps[SEEDS[0]];assert p.tolist()==[int(r['donor_position']) for r in prior] and e==[int(r['position']) for r in prior if r['eligible']=='1'] and len(e)==1061
 assert all(ee_==e for _,ee_ in maps.values());assert len({p.tobytes() for p,_ in maps.values()})==20
 for p,_ in maps.values():
  for i,j in enumerate(p):assert torch.equal(real[i]['eeg_mask'],real[int(j)]['eeg_mask'])
 er=[refs[i] for i in e]
 def priorpred(tag):
  r=readcsv(PRIOR/(tag+'_predictions.csv'));assert len(r)==1421 and [v['target'] for v in r]==refs and [int(v['position']) for v in r]==list(range(1421));return [v['prediction'] for v in r]
 baselines={(mode,tf):priorpred(mode+'_TF_'+('ON' if tf else 'OFF')) for mode in ('eeg','noise','matched_shuffle') for tf in (True,False)}
 dump(O/'design.json',dict(seeds=SEEDS,eligible=e,n=1421,matching='task/subject/exact length and mask/distinct text; same 1061 rows; bijective',frozen_hashes=frozen,source_checkpoint_hashes=json.loads((PRIOR/'source_hashes.json').read_text()),historical_reproduction_pass=False,bootstrap='5000 paired crossed subject and normalized-reference cluster resamples; conditional on 20 frozen maps and checkpoint; map variation separately described',frozen_policy=POLICY['X5'],policy_sha256=POLICY_HASH,wrapper_sha256=ee.sha(Path(__file__))))
 np.savez_compressed(O/'donor_maps.npz',**{str(s):p for s,(p,_) in maps.items()})
 map_hashes={str(s):hashlib.sha256(np.asarray(p,dtype='<i8').tobytes()).hexdigest() for s,(p,_) in maps.items()}
 dump(O/'map_hashes.json',dict(hash_algorithm='SHA256 of little-endian signed 64-bit donor index array',maps=map_hashes,archive_sha256=ee.sha(O/'donor_maps.npz')))
 rows=[];suffs={};base_metrics={}
 for tf in (True,False):
  realp=[baselines['eeg',tf][i] for i in e];noisep=[baselines['noise',tf][i] for i in e];R=sufficient(realp,er);S=[]
  rm=ev.compute_metrics(realp,er);nm=ev.compute_metrics(noisep,er);assert np.allclose(metric(R.sum(0)),[rm[k] for k in MET],atol=1e-8);base_metrics[tf]={'eeg':rm,'noise':nm}
  for seed in SEEDS:
   p,_=maps[seed];a=baselines['matched_shuffle',tf] if seed==SEEDS[0] else predict(model,tok,ev,dsmod,cfg,real,p,tf,refs)
   assert len(a)==1421 and all(a[i]==baselines['eeg',tf][i] for i in range(1421) if i not in set(e))
   b=[a[i] for i in e];m=ev.compute_metrics(b,er);z=sufficient(b,er);assert np.allclose(metric(z.sum(0)),[m[k] for k in MET],atol=1e-8);S.append(z)
   tag=f'map_{seed}_TF_'+('ON' if tf else 'OFF');ee.save_csv(O/(tag+'.csv'),[{'position':i,'reference':refs[i],'prediction':a[i]} for i in e]);rows.append(dict(seed=seed,teacher_forcing=tf,n=len(e),donor_map_sha256=map_hashes[str(seed)],**m,**{'eeg_'+k:rm[k] for k in MET},**{'noise_'+k:nm[k] for k in MET},**{'real_minus_'+k:rm[k]-m[k] for k in MET},**{'real_minus_noise_'+k:rm[k]-nm[k] for k in MET},eeg_over_noise_bleu1=(rm['BLEU-1']/nm['BLEU-1'] if nm['BLEU-1']>0 else None)));dump(O/'partial_map_effects.json',rows);print('FINISHED',tag,flush=True)
  suffs[tf]=(R,np.array(S))
 assert len(rows)==40
 for filename in ('results.csv','map_effects.csv'):
  with (O/filename).open('x') as fp:w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 # Product of resampled subject and normalized-reference multiplicities:
 # paired corpus recomputation across EEG and every shuffle map.
 subjects,si=np.unique([meta[i]['subject'] for i in e],return_inverse=True)
 references,ri=np.unique([ee.norm(r) for r in er],return_inverse=True)
 rng=np.random.default_rng(20261217);weights=[]
 while len(weights)<5000:
  sw=np.bincount(rng.integers(len(subjects),size=len(subjects)),minlength=len(subjects))
  rw=np.bincount(rng.integers(len(references),size=len(references)),minlength=len(references))
  w=sw[si]*rw[ri]
  if w.sum():weights.append(w)
 w=np.asarray(weights)
 dump(O/'bootstrap_design.json',dict(seed=20261217,draws=5000,n_subjects=len(subjects),n_normalized_references=len(references),weight='subject multiplicity × normalized reference multiplicity; redraw empty corpora',map_ensemble='fixed; report map SD/range separately',n_eligible=len(e),conditional_on_checkpoint=True,pairing='same weights in real and all maps; recompute corpus metrics in each draw; average across maps'))
 summary={};primary=None
 for tf,(R,S) in suffs.items():
  realmet=metric(R.sum(0));shuf=metric(S.sum(1));diff=realmet-shuf;D=[]
  for ww in np.array_split(w,50):
   mr=metric(ww@R);ms=metric(np.einsum('be,med->bmd',ww,S)).mean(1);D.append(mr-ms)
  D=np.concatenate(D,0);assert np.isfinite(D).all()
  summary[str(tf)]={k:dict(eeg=float(realmet[i]),noise=float(base_metrics[tf]['noise'][k]),shuffle_mean=float(shuf[:,i].mean()),mean_delta=float(diff[:,i].mean()),map_sd=float(diff[:,i].std(ddof=1)),map_min=float(diff[:,i].min()),map_max=float(diff[:,i].max()),conditional_subject_reference_ci95=np.quantile(D[:,i],[.025,.975]).tolist()) for i,k in enumerate(MET)}
  if not tf:
   j=MET.index('BLEU-1');lo,hi=np.quantile(D[:,j],[.025,.975]);primary=dict(teacher_forcing=False,n=len(e),n_maps=20,mean_delta=float(diff[:,j].mean()),unit='BLEU points',**classify(lo,hi,POLICY['X5']['delta']))
   primary['contrast']='EEG minus mean matched shuffle corpus BLEU-1';primary['conditional_on_fixed_checkpoint_and_maps']=True
 assert primary is not None;dump(O/'margin_decision.json',primary)
 dump(O/'summary.json',dict(results=summary,primary='TF OFF, same eligible 1061',margin_decision=primary,policy_sha256=POLICY_HASH,note='Map count 20; conditional paired subject-reference CI, fixed checkpoint and donor ensemble; map variability separately reported. Zero inclusion is not equivalence. Historical gate failure retained. TF ON is diagnostic only.'))
 (O/'COMPLETE').write_text('X5 20 maps including original; both TF modes\n')
if __name__=='__main__':main()
