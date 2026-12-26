"""R2 original matched audit replay, with fail-closed optional ocular and ET interventions.
Original direct-only keeps packed guidance. Intervention is applied to both recipients and donors.
Verified word-level alignment input is required for exact B/C, not manufactured from sentence length.
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import os,sys,json,hashlib,time
from pathlib import Path
H=_paths.WORK; ROOT=H/'semkey'; O=H/'followup'/'R2'; O.mkdir(parents=True,exist_ok=True)
HASH=json.loads(_paths.HASHES.read_text())['semkey']['sha256']
source=_paths.code('semkey_shuffle.py')
assert hashlib.sha256(source.read_bytes()).hexdigest()==HASH, 'SemKey source differs from reviewed snapshot'
os.chdir(ROOT);sys.path.insert(0,str(ROOT));os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
if (O/'COMPLETE').exists():sys.exit(0)
# Move partially completed runs to separate archive; no changes to historical source/results.
work=O/'run';
if work.exists():work.rename(O/f'run_incomplete_{time.time_ns()}')
s=source.read_text()
def replace(old,new):
 global s
 assert s.count(old)==1,old;s=s.replace(old,new)
replace("OUT=A/'matched_shuffle_v1'; OUT.mkdir(exist_ok=False)",f"OUT=Path({str(work)!r}); OUT.mkdir(exist_ok=False)")
replace("raw_tasks=test['task'].astype(str).tolist()",'''raw_tasks=test['task'].astype(str).tolist()
# Ground-truth guidance must come from original cached labels, not predicted labels.
truth_white=pd.read_pickle(D/'zuco_merged_with_variants_whiten.df')
assert set(cols)<=set(truth_white.columns),'No original ground-truth guidance columns'
truth=truth_white.loc[truth_white.phase=='test',cols].reset_index(drop=True); del truth_white''')
replace("p=perms[0]; pd.DataFrame",'''p=perms[0]; original=A/'matched_shuffle_v1'; oldman=pd.read_csv(original/'manifest.csv',keep_default_na=False); oldperm=np.load(original/'permutations.npz',allow_pickle=False)
assert N==4512 and len(eligible)==369,('Unexpected original coverage',N,len(eligible)); assert np.array_equal(eligible,oldperm['eligible']) and np.array_equal(order,oldperm['official_order']) and np.array_equal(np.stack(perms),oldperm['donors']), 'Original permutations differ'
assert oldman.position.tolist()==list(range(N)) and oldman.target.astype(str).tolist()==target and oldman.donor_position.tolist()==p.tolist()
assert oldman.subject.astype(str).tolist()==[str(r['prompt'][2]) for r in rows] and oldman.task.astype(str).tolist()==[raw_tasks[i] for i in order]
# Source-backed map for A: 104 real channels, indices 0–103 (last original channel dropped).
# Calibration lists must be obtained on independent training sentences and keyed by dataset/task/subject.
input_path=_paths.WORK/'followup_inputs/R2_inputs.json'; cfg=json.loads(input_path.read_text()) if input_path.is_file() else {}
blocked={}; extra_modes=[]; eye={}; rand={}; etperm=None; eteligible=None; coef={}; transform=None; rng2=np.random.default_rng(20261213)
if cfg:
    assert cfg.get('manifest_sha256')==hashlib.sha256((original/'manifest.csv').read_bytes()).hexdigest(), 'Unverified R2 manifest alignment'
    assert cfg.get('calibration_split')=='train' and cfg.get('channel_axis')=='SemKey raw EEG 0:104', 'Unverified channel mapping or calibration provenance'
    eye={k:list(map(int,v)) for k,v in cfg.get('ocular_channels',{}).items()}; assert all(len(v)==20 and len(set(v))==20 and all(0<=i<104 for i in v) for v in eye.values())
    need={'|'.join(map(str,[r['prompt'][1],raw_tasks[order[i]],r['prompt'][2]])) for i,r in enumerate(rows)}
    if set(eye)>=need:
        rand={k:sorted(rng2.choice(104,20,replace=False).tolist()) for k in sorted(need)};extra_modes+=['ocular_real','ocular_shuffled','random_real','random_shuffled'];dump('ocular_channels_by_subject.json',eye);dump('random_channels_by_subject.json',rand)
    else:blocked['A']='Missing verified train-derived 20-channel list for some dataset/task/subject keys'
    # Optional exact word-level residual intervention is prefit from training words and mapped to model input via validated time alignment.
    # Do not substitute time-sample regression for the requested word-level analysis.
    if set(eye)>=need and all(k in cfg for k in ('train_words','test_words_by_position','interval_mapping_source')):
        from r2_word_controls import prepare
        wdf=pd.read_pickle(D/'zuco_merged_with_variants_whiten.df')
        transform,probe=prepare(cfg,wdf,rows,order,raw_tasks,eye,rand);del wdf;dump('ocular_probe.json',probe);extra_modes+=['regress_ocular_real','regress_ocular_shuffled','regress_random_real','regress_random_shuffled']
    else:blocked['B']='Requires verified word-to-128Hz intervals, train rows, and full channel calibration mapping'
    et=cfg.get('et_vectors_by_position',{}); vec={int(k):np.asarray(v,float) for k,v in et.items()}
    if set(eligible)<=set(vec) and all(np.isfinite(vec[int(i)]).all() and vec[int(i)].ndim==1 and len(vec[int(i)])%2==0 and len(vec[int(i)])>0 for i in eligible):
        from scipy.optimize import linear_sum_assignment
        for quant in (.1,.2):
            pp=np.arange(N); used=[]; quality=[]
            for g in valid:
                if len(set(len(vec[int(i)]) for i in g))!=1:continue
                X=np.stack([vec[int(i)] for i in g]); den=np.linalg.norm(X,axis=1); 
                if np.any(den==0):continue
                sim=(X@X.T)/(den[:,None]*den[None,:]); allowed=np.array([[ref[i]!=ref[j] and rows[i]['text uid']!=rows[j]['text uid'] for j in g] for i in g]); keep=np.zeros_like(allowed)
                for a in range(len(g)):
                    jj=np.flatnonzero(allowed[a]); n=max(1,int(np.ceil(len(jj)*quant))); keep[a,jj[np.argsort(-sim[a,jj],kind='stable')[:n]]]=True
                aa,bb=linear_sum_assignment(np.where(keep,-sim,1e6))
                if not keep[aa,bb].all():continue
                pp[np.array(g)[aa]]=np.array(g)[bb];used+=g;quality.extend(sim[aa,bb].tolist())
            if len(used)>=100:etperm=pp;eteligible=np.array(sorted(used),int);dump('et_matching.json',{'eligible':eteligible.tolist(),'quantile':quant,'donors':pp[eteligible].tolist(),'mean_cosine':float(np.mean(quality))});extra_modes+=['et_shuffled'];break
        if etperm is None:blocked['C']='No >=100 exact-mask distinct-text bijective matches at prespecified top 10% or 20%'
    else:blocked['C']='Missing verified aligned TRT/nFix vectors by official position'
else:blocked.update(A='Missing R2_inputs.json (verified training ocular calibration)',B='Missing word-level alignment and train-only regression',C='Missing verified ET vectors')
if transform is None:blocked['ocular_probe']='Requires paired word-level input features and TRT/nFix with sentence-disjoint folds; no validated mapping in archived audit'
dump('epoch0_note.json',{'status':'see separate R2_epoch_audit job'})
# Fixed independent random ground-truth labels from a different normalized text, including cross-task allowed.
rg=np.random.default_rng(20261213); random_truth={}
for i in range(N):
    j=int(rg.integers(0,N))
    while ref[j]==ref[i]:j=int(rg.integers(0,N))
    random_truth[i]={k:truth.iloc[order[j]][k] for k in cols}
dump('blocked_subtasks.json',blocked); dump('ground_truth_guidance_random_design.json',{'seed':20261213,'source':'original test ground-truth labels; distinct normalized target; cross-task allowed','note':'Diagnostic intervention only, not a deployable decoding setup'})
pd.DataFrame''')
replace("t=dict(rows[i]); d=rows[p[i]]",'''t=dict(rows[i]); d=rows[p[i]]
            if mode=='guidance_random': t.update(random_truth[i])
            if mode.startswith('regress_'):
                di=int(p[i]) if mode.endswith('_shuffled') else i; t['eeg']=torch.from_numpy(transform(di,'ocular' if mode.startswith('regress_ocular') else 'random')).float();t['mask']=rows[di]['mask'].clone()
            if mode in ('ocular_real','ocular_shuffled','random_real','random_shuffled','et_shuffled'):
                donor=rows[etperm[i]] if mode=='et_shuffled' else (d if mode.endswith('_shuffled') else t)
                t['eeg']=donor['eeg'].clone();t['mask']=donor['mask'].clone()
                if mode!='et_shuffled':
                    key='|'.join(map(str,[rows[i]['prompt'][1],raw_tasks[order[i]],rows[i]['prompt'][2]])); ch=(eye if mode.startswith('ocular') else rand)[key]; assert t['eeg'].shape[-1]==128; t['eeg'][:,ch]=0''')
replace("for mode in ['both','direct_only','guidance_only','noise','zero']: pred[mode]=run(mode)","for mode in ['both','direct_only','guidance_only','noise','zero','guidance_random']+extra_modes: pred[mode]=run(mode)")
replace("enc=SentenceTransformer('all-mpnet-base-v2',device='cuda:0')","enc=SentenceTransformer('all-mpnet-base-v2',device='cuda:0',local_files_only=True)")
replace("dump('summary.json',summary)",'''dump('summary.json',summary)
# Additional MiniLM analysis uses the same actual predictions, candidate panels, and paired positions.
# Historical MPNet remains separate (original source used MPNet, not MiniLM).
enc2=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cuda:0',local_files_only=True)
e2=enc2.encode(allstr,batch_size=64,normalize_embeddings=True,show_progress_bar=True); TT=e2[[lookup[s] for s in target]]; PP={k:e2[[lookup[process(s)] for s in v]] for k,v in pred.items()}; results={}; outrows=[]
# Full N-way uses distinct normalized target texts, not 4512 duplicated targets.
idxall=np.array(list({r:i for i,r in enumerate(ref)}.values())); fullids={ref[i]:j for j,i in enumerate(idxall)}
for mode,v in PP.items():
    full=[]
    for j in range(0,N,128):
        sims=v[j:j+128]@TT[idxall].T; tr=np.array([fullids[r] for r in ref[j:j+128]]); ties=np.isclose(sims,sims.max(1)[:,None],atol=1e-7,rtol=0);full.extend((ties[np.arange(len(tr)),tr]/ties.sum(1)).tolist())
    results[mode]={'full_rows':N,'distinct_candidates':len(idxall),'full_nway':float(np.mean(full))}
    cc=np.sum(v[eligible]*TT[eligible],axis=1); dp=etperm if mode=='et_shuffled' else p; other=np.sum(v[eligible]*TT[dp[eligible]],axis=1); results[mode]['cosine']=float(cc.mean()); results[mode]['recipient_preference']=float(np.mean((cc-other>1e-7)+.5*(np.abs(cc-other)<=1e-7)))
    scores={}
    for k,c in choices.items():
        ss=np.einsum('id,ijd->ij',v[eligible],TT[c]); tie=np.isclose(ss,ss.max(1)[:,None],atol=1e-7,rtol=0);scores[k]=tie[:,0]/tie.sum(1);results[mode][f'{k}_way']=float(scores[k].mean())
    for j,i in enumerate(eligible):outrows.append({'mode':mode,'position':int(i),'subject':str(rows[i]['prompt'][2]),'dataset':str(rows[i]['prompt'][1]),'reference':ref[i],'cosine':float(cc[j]),'recipient_preference':float((cc[j]-other[j]>1e-7)+.5*(abs(cc[j]-other[j])<=1e-7)),**{f'{k}_way':float(vv[j]) for k,vv in scores.items()}})
df=pd.DataFrame(outrows); df.to_csv(OUT/'minilm_paired_queries.csv',index=False); contrasts=[]
for left,right in [('real','direct_only'),('ocular_real','ocular_shuffled'),('random_real','random_shuffled'),('regress_ocular_real','regress_ocular_shuffled'),('regress_random_real','regress_random_shuffled'),('real','et_shuffled')]:
    if left not in PP or right not in PP:continue
    a=df[df['mode']==left].set_index('position'); b=df[df['mode']==right].set_index('position'); ix=eteligible if right=='et_shuffled' else eligible; a=a.loc[ix];b=b.loc[ix]; su,si=np.unique(a.dataset+'|'+a.subject,return_inverse=True); re,ri=np.unique(a.reference,return_inverse=True); g=np.random.default_rng(20261213)
    for metric in (['cosine'] if right=='et_shuffled' else ['cosine','recipient_preference'])+[f'{k}_way' for k in choices]:
        v=(a[metric]-b[metric]).to_numpy(); boot=[]
        for _ in range(5000):
            w=np.bincount(g.integers(0,len(su),len(su)),minlength=len(su))[si]*np.bincount(g.integers(0,len(re),len(re)),minlength=len(re))[ri]
            if w.sum():boot.append(float(w@v/w.sum()))
        contrasts.append({'left':left,'right':right,'metric':metric,'n':len(v),'delta':float(v.mean()),'ci95_conditional':np.quantile(boot,[.025,.975]).tolist(),'p_not_reported':'No exchangeability justification for paired subject/text-dependent score randomization'})
dump('minilm_summary.json',{'conditions':results,'contrasts':contrasts,'note':'Fixed candidate/subject conditional bootstrap; ET primary contrasts use eligible ET subset only; full N-way distinct texts.'});dump('checkpoint_hashes.json',{'stage2':hashlib.sha256(ck.read_bytes()).hexdigest(),'stage1':hashlib.sha256(s1.read_bytes()).hexdigest()})''')
# For very large checkpoints hash in streaming chunks, not full read.
s=s.replace("hashlib.sha256(ck.read_bytes()).hexdigest()","file_sha(ck)").replace("hashlib.sha256(s1.read_bytes()).hexdigest()","file_sha(s1)")
def file_sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
ns={'__file__':str(source),'__name__':'__main__','file_sha':file_sha};exec(compile(s,str(source),'exec'),ns)
(O/'REPLAY_COMPLETE').write_text('R2 replay completed; blocked_subtasks.json remains authoritative; NOT full R2 completion\n')
if json.loads((work/'blocked_subtasks.json').read_text()):sys.exit(2)
(O/'COMPLETE').write_text('R2 complete\n')
