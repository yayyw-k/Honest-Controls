import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import os,sys,json,hashlib,shutil,datetime
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import pandas as pd

MODE=sys.argv[1]; DEST=Path(sys.argv[2]); H=_paths.WORK
ROOT=H/'semkey'; SOURCE=_paths.code('semkey_shuffle.py')
R2=H/'followup/R2/run'; OLD=ROOT/'audit_pipeline/matched_shuffle_v1'
SEEDS=list(range(20261218,20261238))
ROUTES=('direct_only','guidance_only')
METRICS=('4way','cosine','recipient_preference','recipient_minus_donor_cosine')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()
def write(p,obj):
    Path(p).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=str))
def digest(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def verify_disk(): assert shutil.disk_usage(H).free >= 10*1024**3,'Less than 10 GiB free'
verify_disk()

if MODE=='merge':
    plan=np.load(DEST/'plan.npz',allow_pickle=False)
    manifest=pd.read_csv(DEST/'manifest.csv',keep_default_na=False)
    q=pd.concat([pd.read_csv(DEST/f'gpu{i}'/'paired_queries.csv') for i in (0,1)],ignore_index=True)
    effects=pd.concat([pd.read_csv(DEST/f'gpu{i}'/'map_effects.csv') for i in (0,1)],ignore_index=True)
    assert set(effects.seed)==set(SEEDS)
    assert len(effects)==40 and not effects.duplicated(['seed','route']).any()
    assert not q.duplicated(['seed','route','position','metric']).any()
    for k,s in enumerate(SEEDS):
        ix=np.flatnonzero(plan['retained'][k])
        for r in ROUTES:
            for metric in METRICS:
                part=q[(q.seed==s)&(q.route==r)&(q.metric==metric)]
                assert np.array_equal(np.sort(part.position.to_numpy()),ix),(s,r,metric)
                e=effects[(effects.seed==s)&(effects.route==r)].iloc[0]
                assert np.isclose(part.delta.mean(),e['gap_'+metric],atol=1e-10)
    effects=effects.sort_values(['seed','route']); q=q.sort_values(['seed','route','metric','position'])
    effects.to_csv(DEST/'map_effects.csv',index=False); q.to_csv(DEST/'paired_queries.csv',index=False)
    subjects=(manifest.dataset.astype(str)+'|'+manifest.subject.astype(str)).to_numpy()
    refs=manifest.target.map(lambda s:' '.join(str(s).casefold().split())).to_numpy()
    ix=plan['eligible']; su,si=np.unique(subjects[ix],return_inverse=True); re,ri=np.unique(refs[ix],return_inverse=True)
    retained=plan['retained'][:,ix]
    rng=np.random.default_rng(20261220); W=[]; attempts=0
    while len(W)<5000:
        attempts+=1; assert attempts<100000
        w=np.bincount(rng.integers(len(su),size=len(su)),minlength=len(su))[si]*np.bincount(rng.integers(len(re),size=len(re)),minlength=len(re))[ri]
        if np.all(retained@w>0): W.append(w)
    W=np.stack(W).astype(float); den=W@retained.T
    summary={}
    for r in ROUTES:
        for metric in METRICS:
            a=q[(q.route==r)&(q.metric==metric)].pivot(index='seed',columns='position',values='delta').reindex(index=SEEDS,columns=ix).to_numpy()
            assert np.array_equal(np.isfinite(a),retained)
            means=np.nanmean(a,axis=1)
            boot=((W@np.nan_to_num(a).T)/den).mean(1)
            ci=np.quantile(boot,[.025,.975])
            summary[r+'_'+metric]={'mean':float(means.mean()),'ci95':ci.tolist(),'map_sd':float(means.std(ddof=1)),'map_min':float(means.min()),'map_max':float(means.max()),'positive_maps':int((means>0).sum()),'n_maps':20,'detected':bool(ci[0]>0)}
    write(DEST/'summary.json',summary)
    write(DEST/'COMPLETE.json',{'execution_status':'COMPLETE','scientific_validation':'PENDING','maps':20,'conditions':60,'bootstrap':5000,'bootstrap_attempts':attempts,'eligible_union':int(len(ix))})
    print(json.dumps(summary,indent=2),flush=True)
    sys.exit(0)

# Freeze design before loading prior predictions or generating any new predictions.
if MODE=='prepare':
    assert not (DEST/'design.json').exists()
    reviewed=json.loads(_paths.HASHES.read_text())
    assert sha(SOURCE)==reviewed['semkey']['sha256']
    write(DEST/'design.json',{
      'experiment':'Y1b relaxed matching (revised 1220 instruction)',
      'created_at':datetime.datetime.now().astimezone().isoformat(),
      'post_hoc':True,'source_sha256':sha(SOURCE),'script_sha256':sha(__file__),
      'checkpoint_epoch':0,'seeds':SEEDS,'target':'same original test set, whiten EEG',
      'group':'same raw task, dataset, subject, and whitespace-separated original-text word count; different normalized text and UID; original groupwise bijection; masks may differ',
      'mask':'common=recipient AND donor; retain only if common has >=50% of BOTH original valid counts; filter pairs after bijection, do not redraw; zero invalid EEG positions in every scored condition',
      'guidance':'packed Stage1 guidance kept fixed from recipient for real/direct; exchanged with donor only for guidance_only. No claim that packed guidance is recomputed under common mask.',
      'conditions':['real_common_mask','direct_only','guidance_only'],
      'inference':'original full batches and generate defaults; nonretained rows unchanged and never scored',
      'candidate_panel':'fixed 4-way over union of retained recipients, distinct normalized text, original seed 992',
      'primary':'MiniLM 4-way real_common_mask minus direct_only','secondary':list(METRICS[1:]),
      'bootstrap':'5000 crossed dataset-subject x normalized reference; equally weight each map, within-map weighted mean over retained queries; maps fixed',
      'bootstrap_seed':20261220,'decision':'95% CI lower > 0; no equality claim for CI spanning zero',
      'limit':'relaxing exact mask may increase lexical/length cues; information origin not established'
    })
else:
    design=json.loads((DEST/'design.json').read_text())
    assert design['script_sha256']==sha(__file__) and design['source_sha256']==sha(SOURCE)

# Reuse the verified source's data loading, original ordering and model setup.
WORK=DEST if MODE=='prepare' else DEST/f'gpu{int(sys.argv[3])}'
if MODE=='worker': WORK.mkdir(exist_ok=False)
os.chdir(ROOT); sys.path.insert(0,str(ROOT))
src=SOURCE.read_text()
marker="OUT=A/'matched_shuffle_v1'; OUT.mkdir(exist_ok=False)"
assert src.count(marker)==1
src=src.replace(marker,f'OUT=Path({str(WORK)!r})')
head=src.split('# Exact mask + subject + dataset + task.')[0]
assert 'basepred=base.prediction' in head
exec(compile(head,str(SOURCE),'exec'),globals())
assert N==4512 and ep==0
old=np.load(OLD/'permutations.npz',allow_pickle=False)
assert np.array_equal(order,old['official_order'])
hashes=json.loads((R2/'checkpoint_hashes.json').read_text())
assert hashes['stage2']==sha(ck) and hashes['stage1']==sha(s1)
write(WORK/'checkpoint_hashes.json',hashes)
mask=np.stack([r['mask'].numpy() for r in rows])
assert mask.ndim==2 and np.isin(mask,[0,1]).all()
mask=mask.astype(bool); counts=mask.sum(1)
assert all(tuple(r['eeg'].shape[:1])==tuple(mask[i].shape) for i,r in enumerate(rows))
word_count=np.array([len(str(t).split()) for t in target],dtype=int)
assert (word_count>0).all()
# Use original textual words, not packed Stage1 'length' prediction.
fingerprint=digest(mask)
if MODE=='prepare':
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[tuple(r['prompt'])+(raw_tasks[order[i]],int(word_count[i]))].append(i)
    valid=[]
    for g in groups.values():
        c=Counter(ref[i] for i in g)
        if len(g)>=2 and max(c.values())*2<=len(g): valid.append(g)
    eligible=np.array(sorted(i for g in valid for i in g),dtype=int)
    assert len(eligible)>=24
    # The original algorithm is reused without modifying its randomization.
    f=src[src.index('def permutation(seed):'):src.index('perms=[permutation(')]
    exec(compile(f,str(SOURCE),'exec'),globals())
    maps=np.stack([permutation(s) for s in SEEDS])
    possible=np.zeros(N,dtype=int); possible_mask=np.zeros(N,dtype=int)
    for g in valid:
        for i in g:
            for j in g:
                if ref[i]!=ref[j] and rows[i]['text uid']!=rows[j]['text uid']:
                    possible[i]+=1
                    c=int(np.count_nonzero(mask[i]&mask[j]))
                    if c>0 and 2*c>=counts[i] and 2*c>=counts[j]: possible_mask[i]+=1
    base_eligible=eligible.copy()
    cm=np.stack([(mask & mask[p]).sum(1) for p in maps])
    retain=(cm>0)&(2*cm>=counts[None,:])&(2*cm>=counts[maps])
    retain[:,~np.isin(np.arange(N),base_eligible)]=False
    ix=np.flatnonzero(retain.any(0))
    assert len(ix)>=24 and retain.sum(1).min()>=24
    # Candidate panel uses the original sampling rule on the new fixed eligible union.
    rng=np.random.default_rng(992); rg=defaultdict(list)
    for i in ix: rg[ref[i]].append(int(i))
    keys=list(rg); assert len(keys)>=4
    C4=[]
    for i in ix:
        others=[k for k in keys if k!=ref[i]]
        chosen=rng.choice(len(others),3,replace=False)
        C4.append([i]+[rng.choice(rg[others[j]]) for j in chosen])
    C4=np.array(C4,dtype=int)
    identity={'mask_sha256':fingerprint,'order_sha256':digest(order),'word_count_sha256':digest(word_count)}
    write(DEST/'data_identity.json',identity)
    write(DEST/'map_hashes.json',{str(s):digest(p) for s,p in zip(SEEDS,maps)})
    stats={'official_rows':N,'eligible_before_mask':len(base_eligible),'eligible_union':len(ix),'eligible_each_map':{str(s):int(n) for s,n in zip(SEEDS,retain.sum(1))},
      'strict_eligible':int(len(old['eligible'])),'valid_groups':len(valid),'unique_raw_maps':len(np.unique(maps,axis=0)),
      'allowed_donor_count_before_mask':dict(Counter(map(int,possible[base_eligible]))),
      'allowed_donor_count_after_mask':dict(Counter(map(int,possible_mask[base_eligible]))),
      'map0_overlap':{str(s):float(np.mean(p[base_eligible]==maps[0,base_eligible])) for s,p in zip(SEEDS,maps)},
      'pairwise_overlap_matrix':np.mean(maps[:,None,base_eligible]==maps[None,:,base_eligible],axis=-1).tolist(),
      'varying_donor_positions':int(np.any(maps[:,base_eligible]!=maps[0,base_eligible],axis=0).sum())}
    write(DEST/'overlap_stats.json',stats)
    np.savez_compressed(DEST/'plan.npz',seeds=SEEDS,donors=maps,retained=retain,eligible=ix,base_eligible=base_eligible,common_counts=cm,candidates=C4,official_order=order)
    pd.DataFrame({'position':np.arange(N),'dataset':[r['prompt'][1] for r in rows],'subject':[r['prompt'][2] for r in rows],'task':[raw_tasks[i] for i in order],'uid':[r['text uid'] for r in rows],'target':target,'word_count':word_count,'mask_count':counts,'allowed_donors':possible,'allowed_donors_after_mask':possible_mask}).to_csv(DEST/'manifest.csv',index=False)
    print('PREFLIGHT',json.dumps({k:v for k,v in stats.items() if k!='pairwise_overlap_matrix'},indent=2),flush=True)
    (DEST/'PREFLIGHT_COMPLETE').write_text('Validated relaxed matching\n')
    sys.exit(0)

assert MODE=='worker'
plan=np.load(DEST/'plan.npz',allow_pickle=False)
assert json.loads((DEST/'data_identity.json').read_text())=={'mask_sha256':fingerprint,'order_sha256':digest(order),'word_count_sha256':digest(word_count)}
assert np.array_equal(order,plan['official_order'])
maps=plan['donors']; retain=plan['retained']; ix=plan['eligible']; C4=plan['candidates']
assert list(plan['seeds'])==SEEDS
assert json.loads((DEST/'map_hashes.json').read_text())=={str(s):digest(p) for s,p in zip(SEEDS,maps)}
candidate_index={int(i):j for j,i in enumerate(ix)}
# Instantiate the exact original checkpoint only after the plan has been frozen.
model_src=src[src.index("config=dict(model_name="):src.index("def synthetic_guidance(b):")]
exec(compile(model_src,str(SOURCE),'exec'),globals())
enc=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cuda:0',local_files_only=True)
def embed(s): return enc.encode(s,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
T=embed(target)
@torch.no_grad()
def infer(mode,p,use):
    predictions=[]; offset=0
    for bb in tqdm(batches,desc=mode):
        items=[]
        for i in range(offset,offset+len(bb)):
            r=rows[i]; t=dict(r)
            if use[i]:
                j=int(p[i]); d=rows[j]
                common=r['mask'].bool() & d['mask'].bool()
                n=int(common.sum())
                assert n>0 and 2*n>=counts[i] and 2*n>=counts[j]
                assert r['prompt']==d['prompt'] and raw_tasks[order[i]]==raw_tasks[order[j]] and word_count[i]==word_count[j]
                assert ref[i]!=ref[j] and r['text uid']!=d['text uid']
                eeg=d['eeg'] if mode=='direct_only' else r['eeg']
                t['eeg']=torch.where(common.unsqueeze(-1),eeg,torch.zeros_like(eeg))
                t['mask']=common.to(r['mask'].dtype)
                if mode=='guidance_only':
                    for k in cols: t[k]=d[k]
            items.append(t)
        b=default_collate(items); b={k:v.to(DEVICE) if torch.is_tensor(v) else v for k,v in b.items()}
        predictions.extend(model.generate(b)); offset+=len(bb)
    assert len(predictions)==N
    return predictions
def score(PP,pos,donors):
    c=C4[[candidate_index[int(i)] for i in pos]]
    sims=np.einsum('id,ijd->ij',PP,T[c]); tie=np.isclose(sims,sims.max(1)[:,None],atol=1e-7,rtol=0)
    rec=np.sum(PP*T[pos],axis=1); donor=np.sum(PP*T[donors],axis=1); delta=rec-donor
    return {'4way':tie[:,0]/tie.sum(1),'cosine':rec,'recipient_preference':(delta>1e-7)+.5*(np.abs(delta)<=1e-7),'recipient_minus_donor_cosine':delta}
gpu=int(sys.argv[3]); subset=range(0,10) if gpu==0 else range(10,20)
effect=[]; queries=[]
for k in subset:
    verify_disk()
    seed=SEEDS[k]; p=maps[k]; use=retain[k]; pos=np.flatnonzero(use); donors=p[pos]
    assert np.array_equal((mask[pos]&mask[donors]).sum(1),plan['common_counts'][k,pos])
    preds={}
    for mode in ('real_common_mask','direct_only','guidance_only'):
        print('RUNNING',seed,mode,'eligible',len(pos),flush=True)
        all_pred=infer(mode,p,use)
        preds[mode]=[all_pred[i] for i in pos]
        pd.DataFrame({'position':pos,'donor_position':donors,'target':[target[i] for i in pos],'prediction':preds[mode],'common_count':plan['common_counts'][k,pos],'recipient_count':counts[pos],'donor_count':counts[donors]}).to_csv(WORK/f'{mode}_seed{seed}.csv',index=False)
        print('FINISHED',seed,mode,flush=True)
    base=score(embed([process(t) for t in preds['real_common_mask']]),pos,donors)
    for r in ROUTES:
        v=score(embed([process(t) for t in preds[r]]),pos,donors)
        row={'seed':seed,'route':r,'n':len(pos)}
        for metric in METRICS:
            delta=base[metric]-v[metric]
            row.update({'real_'+metric:float(base[metric].mean()),'shuffle_'+metric:float(v[metric].mean()),'gap_'+metric:float(delta.mean())})
            queries.extend({'seed':seed,'route':r,'position':int(i),'metric':metric,'delta':float(d)} for i,d in zip(pos,delta))
        effect.append(row)
    pd.DataFrame(effect).to_csv(WORK/'map_effects.csv',index=False)
    pd.DataFrame(queries).to_csv(WORK/'paired_queries.csv',index=False)
    print('MAP_COMPLETE',seed,'direct_gap',effect[-2]['gap_4way'],flush=True)
(WORK/'SHARD_COMPLETE').write_text('10 maps complete\n')
