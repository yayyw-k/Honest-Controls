"""E-E Run2 FiLM-only checkpoint re-evaluation; no source/data modification.
Same original metrics and beam decoder, same trial set. One fixed matched
real EEG derangement compared only over eligible positions.
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import argparse, csv, gc, hashlib, json, os, random, sys, zipfile
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, DataLoader

H=_paths.WORK
ROOT=_paths.SPIKEGPT_ROOT
CK=_paths.SPIKEGPT_CKPT
CFG=ROOT/'configs/run2_film_only.yaml'
PY=_paths.PYTHON_LEGACY
EXPECTED={'src/eval.py':'4de2bad660ad72ac290e1f851ab98eba83eb0f1e162d53447e5a8c5fd971cbd4',
          'src/data/dataset.py':'417155ca2fdcddae734eb2e2a1457a3607237cb0884899a3cd04bb6d9d28508f'}
FILELIST=['task1-SR-dataset.pickle','task2-NR-dataset.pickle','task2-NR-2.0-dataset.pickle']
EXPECTED_COUNTS={'train':10842,'dev':1352,'test':1421}
HIST={
 ('eeg',True):[25.47,11.33,4.84,2.30,28.93,27.45,27.96,83.68],
 ('eeg',False):[6.96,2.83,1.23,0.50,17.09,9.62,11.50,97.74],
 ('noise',True):[21.03,9.14,3.82,1.90,25.00,23.36,23.84,86.58],
 ('noise',False):[0.41,0.16,0.06,0.01,7.56,2.74,3.75,98.52],
}
METRICS=['BLEU-1','BLEU-2','BLEU-3','BLEU-4','ROUGE1-P','ROUGE1-R','ROUGE1-F','WER']
# Frozen tolerance before evaluating shared reference (rounded log, no old hash).
TOL=.05
PRIOR=_paths.WORK.joinpath('stage/EE_1217_20261217_125918_KW8XK9')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def dump(p,x):
    Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def norm(t):
    return ' '.join(str(t).casefold().split())

def save_csv(p,rows):
    assert rows
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def package(out):
    tmp=out/'EE_results.tmp'; dest=out/'EE_results.zip'
    files=[p for p in out.iterdir() if p.is_file() and (p.suffix in ('.json','.csv','.txt','.yaml','.log') or p.name=='EE_SHARED_CHECKPOINT_COMPLETE') and p.stat().st_size<15*1024**2]
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):z.write(p,p.name)
        z.write(Path(__file__),'source/ee_runner.py')
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(dest)

def compatible(cfg,old):
    # Compare behavior-defining settings, not absolute path/output names.
    for key in ('task_combo','eeg_dim','split','max_eeg_len','max_text_len','eeg_norm'):
        assert old['data'][key]==cfg['data'][key],('checkpoint config data mismatch',key)
    for key in ('eeg_encoder','conditioning','film'):
        assert old['model'][key]==cfg['model'][key],('checkpoint config model mismatch',key)
    assert old['model'].get('lora',{}).get('enable',False)==False
    for key in ('n_layer','n_embd','ctx_len'):
        assert old['model']['spikegpt'][key]==cfg['model']['spikegpt'][key]
    assert old['project']['seed']==cfg['project']['seed']==312
    assert old['train']['batch_size']==cfg['train']['batch_size']==32
    for key in ('beam_size','repetition_penalty','no_repeat_ngram_size'):
        if key in old.get('eval',{}):assert old['eval'][key]==cfg['eval'][key]

def trace_metadata(real,cfg,dsmod):
    # Rebuild only test samples in the original loop order, validating the
    # actual arrays/text against the untouched original test dataset.
    all_meta=[];irow=0
    pkldir=Path(cfg['data']['zuco_root'])/'pickle'
    for task,filename in zip(cfg['data']['task_combo'],FILELIST):
        dd=dsmod.load_pickles(str(pkldir),[filename])[0]
        subjects=list(dd)
        total=len(dd[subjects[0]])
        tr=int(cfg['data']['split'][0]*total);dv=tr+int(cfg['data']['split'][1]*total)
        for subj in subjects:
            assert len(dd[subj])==total
            for j in range(dv,total):
                s=real._build_sample(dd[subj][j])
                if s is None:continue
                ref=real.samples[irow]
                assert s['text']==ref['text'] and s['eeg_len']==ref['eeg_len']
                assert torch.equal(s['eeg'],ref['eeg']) and torch.equal(s['eeg_mask'],ref['eeg_mask'])
                all_meta.append({'position':irow,'task':task,'subject':str(subj),'sentence_index':j,
                                 'eeg_len':s['eeg_len'],'target':s['text']})
                irow+=1
        del dd
        gc.collect()
    assert irow==len(real)==1421
    return all_meta

def donors(meta):
    groups=defaultdict(list)
    for m in meta:groups[(m['task'],m['subject'],m['eeg_len'])].append(m['position'])
    rng=np.random.default_rng(20261217);p=np.arange(len(meta));eligible=[]
    for key,g in sorted(groups.items()):
        blocks=defaultdict(list)
        for i in g:blocks[norm(meta[i]['target'])].append(i)
        mx=max(map(len,blocks.values()))
        if len(g)<2 or mx*2>len(g):continue
        b=list(blocks.values());rng.shuffle(b)
        for x in b:rng.shuffle(x)
        a=np.array([i for x in b for i in x]);shift=int(rng.integers(mx,len(a)-mx+1))
        p[a]=np.roll(a,shift);eligible.extend(map(int,a))
    eligible=sorted(eligible)
    assert len(set(p.tolist()))==len(meta)
    for i in eligible:
        j=int(p[i]);a,b=meta[i],meta[j]
        assert i!=j and norm(a['target'])!=norm(b['target'])
        assert (a['task'],a['subject'],a['eeg_len'])==(b['task'],b['subject'],b['eeg_len'])
    # Minimum one original batch; otherwise report insufficient coverage.
    assert len(eligible)>=32,('too few matched trials',len(eligible))
    return p,eligible

class MatchedDataset(Dataset):
    def __init__(self,real,p):self.real=real;self.p=p
    def __len__(self):return len(self.real)
    def __getitem__(self,i):
        s=self.real[i];d=self.real[int(self.p[i])]
        assert torch.equal(s['eeg_mask'],d['eeg_mask'])
        return {**s,'eeg':d['eeg']}

def main(out):
    assert CK.is_file() and CFG.is_file()
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    os.chdir(ROOT);sys.path.insert(0,str(ROOT))
    for rel,digest in EXPECTED.items():assert sha(ROOT/rel)==digest,('source changed',rel)
    from src import eval as ev
    from src.data import dataset as dsmod
    from src.models.eeg2text_spikegpt import EEG2TextSpikeGPT

    cfg=yaml.safe_load(CFG.read_text());ecfg=cfg['eval'];sg=cfg['model']['spikegpt'];enc=cfg['model']['eeg_encoder']
    assert cfg['data']['task_combo']==['SR_v1','NR_v1','NR_v2']
    assert cfg['data']['split']==[.8,.1,.1] and cfg['data']['eeg_norm']=='per_band'
    assert cfg['data']['eeg_dim']==840 and cfg['data']['max_eeg_len']==cfg['data']['max_text_len']==56
    assert cfg['model']['film'] is True and not cfg['model']['lora']['enable']
    assert ecfg['teacher_forcing']==[True,False] and ecfg['beam_size']==5
    assert ecfg['repetition_penalty']==5.0 and ecfg['no_repeat_ngram_size']==2

    random.seed(312);np.random.seed(312);torch.manual_seed(312);torch.cuda.manual_seed_all(312)
    (out/'run2_film_only.yaml').write_text(CFG.read_text())
    print('Hashing checkpoint and original code/data files',flush=True)
    artifact_paths=[CK,CFG,ROOT/sg['weights'],ROOT/sg['tokenizer']]
    artifact_paths += [ROOT/cfg['data']['zuco_root']/'pickle'/p for p in FILELIST]
    artifact_paths += list((ROOT/'src/models').glob('*.py'))+[ROOT/k for k in EXPECTED]
    hashes={str(p):{'realpath':str(p.resolve()),'bytes':p.stat().st_size,'sha256':sha(p)} for p in artifact_paths}
    assert hashes==json.loads((PRIOR/'source_hashes.json').read_text()),'Source/model/data artifact hashes changed'
    dump(out/'source_hashes.json',hashes)
    # Shared laboratory reference weights, loaded from the explicitly identified path.
    # Safe weights-only deserialization; do not fall back to unrestricted pickle.
    ckpt=torch.load(CK,map_location='cpu',weights_only=True)
    assert ckpt['eeg_mode']=='eeg' and int(ckpt['epoch'])==1
    assert abs(float(ckpt['dev_loss'])-4.4680)<.001
    compatible(cfg,ckpt['config'])
    dump(out/'checkpoint_metadata.json',{'epoch':int(ckpt['epoch']),'dev_loss':float(ckpt['dev_loss']),
         'eeg_mode':ckpt['eeg_mode'],'config':ckpt['config'],
         'note':'Shared reference matches historical metadata; original preview checkpoint SHA unavailable.'})
    model=EEG2TextSpikeGPT(spikegpt_ckpt=sg['weights'],eeg_dim=cfg['data']['eeg_dim'],
        ctx_len=sg['ctx_len'],mte_layers=enc['n_layer'],mte_heads=enc['n_head'],
        mte_d_ff=enc['d_ff'],use_film=True,device=cfg['train']['device'],verbose=False)
    model.load_state_dict(ckpt['model'],strict=True);del ckpt
    tok=dsmod.load_tokenizer(sg['tokenizer'])
    scores=[];preds={};refs=None;real=None;metadata=None
    def evaluate(mode,tf,loader):
        nonlocal refs
        tag=mode+'_TF_'+('ON' if tf else 'OFF')
        print('RUNNING',tag,flush=True)
        m,p,r=ev.run_scenario(model,loader,tok,teacher_forcing=tf,beam_size=ecfg['beam_size'],
            max_len=cfg['data']['max_text_len'],rep_pen=ecfg['repetition_penalty'],
            no_repeat=ecfg['no_repeat_ngram_size'])
        if refs is None:refs=r
        else:assert refs==r,'Reference order changed'
        assert len(p)==len(r)==1421
        preds[(mode,tf)]=p
        save_csv(out/(tag+'_predictions.csv'),[{'position':i,'target':a,'prediction':b} for i,(a,b) in enumerate(zip(r,p))])
        row={'condition':mode,'teacher_forcing':tf,'scope':'full' if mode!='matched_shuffle' else 'full_mixed_diagnostic','n':len(r),**{k:float(m[k]) for k in METRICS}}
        scores.append(row);dump(out/(tag+'_metrics.json'),row);package(out)
        print('FINISHED',tag,m,flush=True)
        return m
    try:
        import shutil
        loaders=dsmod.build_dataloaders(cfg,tok,eeg_mode='eeg')
        assert {k:len(v.dataset) for k,v in loaders.items()}==EXPECTED_COUNTS
        real=loaders['test'].dataset
        del loaders;gc.collect()
        prior_files={}
        for mode in ('eeg','noise'):
            for tf in (True,False):
                tag=mode+'_TF_'+('ON' if tf else 'OFF')
                predfile=PRIOR/(tag+'_predictions.csv')
                metricfile=PRIOR/(tag+'_metrics.json')
                with predfile.open(newline='') as f:rows=list(csv.DictReader(f))
                assert len(rows)==1421 and [int(x['position']) for x in rows]==list(range(1421))
                r=[x['target'] for x in rows];p=[x['prediction'] for x in rows]
                if refs is None:refs=r
                else:assert r==refs
                row=json.loads(metricfile.read_text())
                assert row['condition']==mode and row['teacher_forcing']==tf and row['n']==1421
                recomputed=ev.compute_metrics(p,r)
                assert all(abs(recomputed[k]-row[k])<1e-8 for k in METRICS),tag
                scores.append(row);preds[(mode,tf)]=p
                for f in (predfile,metricfile):
                    prior_files[f.name]=sha(f);shutil.copy2(f,out/f.name)
                print('REUSED_VERIFIED',tag,flush=True)
        dump(out/'reused_baseline_hashes.json',prior_files)
        shutil.copy2(PRIOR/'historical_reproduction_gate.json',out/'historical_reproduction_gate_original.json')
        gates=[]
        for row in scores:
            old=HIST[row['condition'],row['teacher_forcing']]
            errors={k:float(row[k]-v) for k,v in zip(METRICS,old)}
            gates.append({'condition':row['condition'],'teacher_forcing':row['teacher_forcing'],'delta_pp':errors,
                         'pass':all(abs(x)<=TOL for x in errors.values())})
        dump(out/'historical_reproduction_gate.json',{'tolerance_pp':TOL,'rows':gates})
        package(out)
        assert json.loads((out/'historical_reproduction_gate.json').read_text())==json.loads((PRIOR/'historical_reproduction_gate.json').read_text())
        assert all(r['pass'] for r in gates if r['condition']=='eeg')
        assert not all(r['pass'] for r in gates)
        dump(out/'continuation_protocol.json',{'historical_gate_pass':False,'historical_tolerance_pp':TOL,'classification':'separate within-shared-checkpoint matched shuffle audit, not exact historical reproduction','baseline':'saved EEG/noise predictions verified by same reference order, metric recomputation, all artifact SHA256 and original gate identity','new_conditions':'matched real shuffle TF ON and OFF only','note':'Original exact historical gate failure retained. No change to threshold, checkpoint or donor design.'})
        print('HISTORICAL_GATE_FAILED_RETAINED; CONTINUING_SEPARATE_SHARED_CHECKPOINT_AUDIT',flush=True)
        metadata=trace_metadata(real,cfg,dsmod)
        assert [m['target'] for m in metadata]==refs
        p,eligible=donors(metadata)
        es=set(eligible)
        save_csv(out/'matched_manifest.csv',[{**m,'donor_position':int(p[i]),'eligible':int(i in es)} for i,m in enumerate(metadata)])
        dump(out/'matched_design.json',{'seed':20261217,'n':len(metadata),'eligible':len(eligible),
            'eligible_fraction':len(eligible)/len(metadata),'matching':'task / subject / exact EEG length (mask) / distinct normalized text; bijective',
            'n_donor_maps':1,'outside_eligible':'unchanged; full shuffled metric is mixed and diagnostic only'})
        shuffled=DataLoader(MatchedDataset(real,p),batch_size=cfg['train']['batch_size'],shuffle=False,
            collate_fn=dsmod.collate_fn,num_workers=4,pin_memory=True)
        for tf in (True,False):evaluate('matched_shuffle',tf,shuffled)
        for mode in ('eeg','noise','matched_shuffle'):
            for tf in (True,False):
                m=ev.compute_metrics([preds[mode,tf][i] for i in eligible],[refs[i] for i in eligible])
                scores.append({'condition':mode,'teacher_forcing':tf,'scope':'eligible_paired','n':len(eligible),**{k:float(m[k]) for k in METRICS}})
        save_csv(out/'results.csv',scores)
        primary={r['condition']:r for r in scores if r['scope']=='eligible_paired' and not r['teacher_forcing']}
        dump(out/'summary.json',{'results':scores,'primary_scope':'same eligible paired subset; TF OFF','historical_reproduction_pass':False,'classification':'separate within-shared-checkpoint matched shuffle audit, not exact historical reproduction',
            'primary_bleu1_delta_pp':{'real_minus_noise':primary['eeg']['BLEU-1']-primary['noise']['BLEU-1'],
            'real_minus_matched_shuffle':primary['eeg']['BLEU-1']-primary['matched_shuffle']['BLEU-1']},
            'limitations':'Fixed shared checkpoint, original noise implementation, one matched donor map; descriptive, not population significance; historical byte identity not proved. Noise-trained model not trained in this run.'})
        (out/'EE_SHARED_CHECKPOINT_COMPLETE').write_text('Shared checkpoint matched shuffle audit complete. Historical reproduction gate FAILED; not exact historical reproduction.\n')
        print('EE_SHARED_CHECKPOINT_COMPLETE',flush=True)
    finally:
        package(out)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    assert args.output.is_dir()
    try:
        main(args.output.resolve())
    except Exception as e:
        (args.output/'failure.txt').write_text(repr(e)+'\n')
        package(args.output.resolve())
        raise
