"""Matched real-EEG audit using the supplied SemKey E2E implementation.
Run from SemKey repository with PYTHONPATH=. and CUDA_VISIBLE_DEVICES=3.
No training or writes to original checkpoints/data. Only trusted local pickles.
"""
import os, sys, json, hashlib, copy, re, random
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, default_collate
from tqdm import tqdm
from data.e2e_datamodule import E2EDataset
from data.datamodule import GLIMSampler
from model.semkey_e2e import SEMKEY_Stage2_E2E
from sentence_transformers import SentenceTransformer

ROOT=Path.cwd(); A=ROOT/'audit_pipeline'; D=ROOT/'data/zuco_preprocessed_dataframe'
OUT=A/'matched_shuffle_v1'; OUT.mkdir(exist_ok=False)
DEVICE=torch.device('cuda:0'); assert torch.cuda.device_count()==1
SEED=648; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
keys=['dataset','task','subject','text uid','input text','phase']
cols=['sentiment label','topic_label','length','surprisal']
pcols=['pred_sentiment_label','pred_topic_label','pred_length','pred_surprisal']

def dump(name,x):
    (OUT/name).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False,default=str))
def norm(x): return ' '.join(str(x).casefold().split())
def process(x): return str(x).split('Target:')[-1].strip()
def one(xs):
    xs=list(xs); assert len(xs)==1,xs; return xs[0]

# Read the same cached data as E2EDataModule, keeping only test rows in memory.
white=pd.read_pickle(D/'zuco_merged_with_variants_whiten.df')
meta=white[keys].reset_index(drop=True).copy(); test=white.loc[white.phase=='test',keys+['eeg','mask']].copy(); del white
pack=pd.read_pickle(D/'semkey_stage1_predictions.df')
assert meta.equals(pack[keys].reset_index(drop=True)), 'Packed rows not aligned'
assert not pack[pcols].isna().any().any()
for k,p in zip(cols,pcols): test[k]=pack.loc[pack.phase=='test',p].to_numpy()
dump('split_overlap.json',{'train_test_text_overlap':len(set(meta.loc[meta.phase=='train','input text'].map(norm))&set(test['input text'].map(norm))), 'train_test_uid_overlap':len(set(meta.loc[meta.phase=='train','text uid'])&set(test['text uid'])), 'train_test_subject_overlap':len(set(zip(meta.loc[meta.phase=='train','dataset'],meta.loc[meta.phase=='train','subject']))&set(zip(test.dataset,test.subject)))})
del pack,meta
raw_tasks=test['task'].astype(str).tolist()
DS=E2EDataset(test,'test',False,[]); del test
sampler=GLIMSampler(DS,DS.data['text uid'],'test',24)
batches=[list(map(int,b)) for b in sampler]; order=np.array([i for b in batches for i in b]); assert len(set(order))==len(order),'Repeated sampler rows: inspect before pairing'
rows=[DS[int(i)] for i in order]; N=len(rows); target=[r['target text'] for r in rows]; ref=[norm(t) for t in target]
ck=one(A.glob('stage2/**/best_loss.pt')); s1=one(A.glob('stage1/**/model-epoch37-acc_sentiment0.7831.ckpt'))
state=torch.load(ck,map_location='cpu',weights_only=False); ep=int(state['epoch'])
base=pd.read_csv(ck.parent/f'e2e_epoch{ep}.csv').fillna('')
assert len(base)==N and base.target.astype(str).tolist()==target,'Official CSV order mismatch: stop rather than guess'
basepred=base.prediction.astype(str).tolist()
# Exact mask + subject + dataset + task. Distinct normalized reference and UID.
groups=defaultdict(list)
for i,r in enumerate(rows):
    m=r['mask'].numpy(); key=tuple(r['prompt'])+(raw_tasks[order[i]],m.shape,m.dtype.str,hashlib.sha256(m.tobytes()).hexdigest())
    groups[key].append(i)
valid=[]
for g in groups.values():
    counts=Counter(ref[i] for i in g)
    if len(g)>=2 and max(counts.values())*2<=len(g): valid.append(g)
eligible=np.array(sorted(i for g in valid for i in g),dtype=int)
dump('coverage.json',{'official_rows':N,'eligible':len(eligible),'eligible_fraction':len(eligible)/N,'eligible_groups':len(valid),'all_groups':len(groups),'checkpoint':str(ck),'epoch':ep,'matching':'same task/dataset/subject/exact mask; distinct normalized text; bijection; groups with majority text excluded'})
print('COVERAGE',len(eligible),N,flush=True)
assert len(eligible)>=24,'Too few exact-match trials; report coverage, do not silently relax mask matching'

def permutation(seed):
    rng=np.random.default_rng(seed); p=np.arange(N)
    for g in valid:
        blocks=defaultdict(list)
        for i in g: blocks[ref[i]].append(i)
        b=list(blocks.values()); rng.shuffle(b)
        for q in b: rng.shuffle(q)
        a=np.array([i for q in b for i in q]); mx=max(map(len,b)); shift=int(rng.integers(mx,len(a)-mx+1))
        p[a]=np.roll(a,shift)
    assert len(set(p))==N and all(ref[i]!=ref[p[i]] and rows[i]['text uid']!=rows[p[i]]['text uid'] for i in eligible)
    return p
perms=[permutation(312+i) for i in range(20)]; np.savez_compressed(OUT/'permutations.npz',eligible=eligible,official_order=order,donors=np.stack(perms))
p=perms[0]; pd.DataFrame({'position':np.arange(N),'dataset':[r['prompt'][1] for r in rows],'subject':[r['prompt'][2] for r in rows],'task':[raw_tasks[i] for i in order],'uid':[r['text uid'] for r in rows],'target':target,'donor_position':p,'eligible':np.isin(np.arange(N),eligible)}).to_csv(OUT/'manifest.csv',index=False)

# Reconstruct the exact official inference model; preserve original packed guidance for Real.
config=dict(model_name='google/flan-t5-large',freeze_strategy='full_freeze_llm',lora_rank=8,use_ei=True,use_projector=True,prompt_type='default',device='cuda:0',cache_dir=str(D/'hf_cache'))
loss=dict(use_align_loss=False,use_aux_loss=True,w_align=.2,w_llm=1.5,w_sentiment=.25,w_topic=.25,w_length=.25,w_surprisal=.25)
model=SEMKEY_Stage2_E2E(str(s1),config,loss)
# Original Stage1 encoder is needed for synthetic-control guidance (not fine-tuned E2E weights).
orig=copy.deepcopy(model.stage1).to(DEVICE).eval()
model.load_state_dict(state['model_state_dict'],strict=True); del state
model=model.to(DEVICE).eval()

def synthetic_guidance(b):
    # Mirrors predict_step's EEG->head path, without unused text decoding.
    with torch.autocast('cuda',dtype=torch.bfloat16):
        prompts=b['prompt'] if orig.use_prompt else [['<UNK>']*len(b['eeg']) for _ in range(3)]
        pe=orig.p_embedder(orig.p_embedder.encode(prompts,device=DEVICE),orig.eval_pembed)
        h,_=orig.eeg_encoder(b['eeg'],b['mask'],pe)
        _,e=orig.aligner.embed_eeg(h,None)
        b['sentiment label']=[orig.classification_tasks['sentiment'][i] for i in orig.sentiment_classifier(e).argmax(1).tolist()]
        b['topic_label']=[orig.classification_tasks['topic'][i] for i in orig.topic_classifier(e).argmax(1).tolist()]
        b['length']=orig.denormalize_predictions(orig.length_regressor(e).squeeze(-1),'length').float().cpu().tolist()
        b['surprisal']=orig.denormalize_predictions(orig.surprisal_regressor(e).squeeze(-1),'surprisal').float().cpu().tolist()
    return b

@torch.no_grad()
def run(mode):
    out=[]; offset=0
    for bb in tqdm(batches,desc=mode):
        ix=np.arange(offset,offset+len(bb)); offset+=len(bb)
        items=[]
        for i in ix:
            t=dict(rows[i]); d=rows[p[i]]
            if mode in ('both','direct_only'): t['eeg']=d['eeg']; t['mask']=d['mask']
            if mode in ('both','guidance_only'):
                for k in cols:t[k]=d[k]
            items.append(t)
        b=default_collate(items); b={k:v.to(DEVICE) if torch.is_tensor(v) else v for k,v in b.items()}
        if mode in ('noise','zero'):
            x=b['eeg']; mask=b['mask'].bool().unsqueeze(-1); assert x.shape[:2]==mask.shape[:2]
            if mode=='noise':
                # per-trial/channel mean and std of observed valid signal; keep padding unchanged
                den=mask.sum(1,keepdim=True).clamp_min(1); mu=(x*mask).sum(1,keepdim=True)/den
                sd=(((x-mu).square()*mask).sum(1,keepdim=True)/den).sqrt()
                z=torch.randn_like(x)*sd+mu
            else:z=torch.zeros_like(x)
            b['eeg']=torch.where(mask,z,x); b=synthetic_guidance(b)
        out.extend(model.generate(b))
    pd.DataFrame({'prediction':out,'target':target}).to_csv(OUT/f'{mode}.csv',index=False)
    return out

pred={}; pred['real']=run('real')
match=float(np.mean([a==b for a,b in zip(pred['real'],basepred)])); cleaned=float(np.mean([process(a)==process(b) for a,b in zip(pred['real'],basepred)]))
dump('baseline_check.json',{'exact_raw_agreement':match,'exact_clean_agreement':cleaned,'n':N})
print('BASELINE AGREEMENT',match,cleaned,flush=True)
# Reproduced output defines all paired modes; mismatch with saved baseline is documented, not suppressed.
for mode in ['both','direct_only','guidance_only','noise','zero']: pred[mode]=run(mode)
del model,orig; torch.cuda.empty_cache()
# Official text cleanup. Fixed, distinct-reference N-way retrieval, same candidates for every condition.
enc=SentenceTransformer('all-mpnet-base-v2',device='cuda:0')
allstr=list(dict.fromkeys(target+[process(x) for a in pred.values() for x in a]))
emb=enc.encode(allstr,batch_size=64,normalize_embeddings=True,show_progress_bar=True); lookup={s:i for i,s in enumerate(allstr)}
T=emb[[lookup[s] for s in target]]; P={k:emb[[lookup[process(s)] for s in v]] for k,v in pred.items()}
# Fixed candidates: select distinct normalized texts from eligible trials; target always included.
rng=np.random.default_rng(992); refgroups=defaultdict(list)
for i in eligible:refgroups[ref[i]].append(i)
refkeys=list(refgroups); nways=[n for n in [2,4,10,24] if len(refkeys)>=n]
choices={}
for n in nways:
    arr=[]
    for i in eligible:
        others=[k for k in refkeys if k!=ref[i]]
        kk=rng.choice(len(others),n-1,replace=False); arr.append([i]+[rng.choice(refgroups[others[j]]) for j in kk])
    choices[n]=np.array(arr)
np.savez_compressed(OUT/'candidates.npz',**{str(n):a for n,a in choices.items()})

def score(PP,idx=eligible):
    out={'n':len(idx),'cosine':float(np.mean(np.sum(PP[idx]*T[idx],axis=1)))}
    for n,a in choices.items():
        # Fractional credit for ties; prevents deterministic index advantage.
        s=np.einsum('id,ijd->ij',PP[eligible],T[a]); m=s.max(1); tie=np.isclose(s,m[:,None],atol=1e-7,rtol=0); out[f'{n}_way']=float(np.mean(tie[:,0]/tie.sum(1)))
    return out
summary={k:score(v) for k,v in P.items()}

# Actual donor generation vs original donor prediction measures batch/prompt padding effects.
summary['actual_vs_offline_donor_text_agreement']=float(np.mean([process(pred['both'][i])==process(pred['real'][p[i]]) for i in eligible]))
if summary['actual_vs_offline_donor_text_agreement']==1.0:
    summary['offline_both_20']=[score(P['real'][q]) for q in perms]
    summary['offline_both_mean']={k:float(np.mean([s[k] for s in summary['offline_both_20']])) for k in summary['offline_both_20'][0]}
else:
    summary['offline_status']='Not validated; only actual shuffled inference is primary.'
# Two-choice donor/recipient comparisons with symmetric half credit on ties.
for mode,v in P.items():
    a=np.sum(v[eligible]*T[eligible],axis=1); b=np.sum(v[eligible]*T[p[eligible]],axis=1); delta=a-b
    summary[mode]['recipient_preference']=float(np.mean((delta>1e-7)+.5*(np.abs(delta)<=1e-7)))
    summary[mode]['recipient_minus_donor_cosine']=float(np.mean(delta))
# Paired per-row differences preserved; subject/sentence clustered inference can follow.
pd.DataFrame({'position':eligible,**{k:np.sum(v[eligible]*T[eligible],axis=1) for k,v in P.items()}}).to_csv(OUT/'paired_cosines.csv',index=False)
dump('summary.json',summary)
print(json.dumps({k:v for k,v in summary.items() if k!='offline_both_20'},indent=2),flush=True)
print('AUDIT_COMPLETE',flush=True)
