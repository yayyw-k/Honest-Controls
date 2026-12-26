"""Y8: pre-fixed lexical length/mask stratification, no new model inference."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import datetime as dt, hashlib, json, zipfile, io, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import spearmanr

H=_paths.WORK
OUT=H/'semkey/donor20_1220/Y8_length_strata'
A=H/'Y1a_results.zip'
B=H/'Y1b_results.zip'
DF=H/'semkey/data/zuco_preprocessed_dataframe/zuco_merged_with_variants_whiten.df'
TASK={'task1':'SR','task2':'NR','task3':'TSR'}
BOOT=5000; SEED=20261220; TLEN=1280
METRICS=('4way','recipient_preference')
def log(*x):print(*x,flush=True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def now():return dt.datetime.now().astimezone().isoformat()
def write(p,v):
    (OUT/p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False,default=str))
def norm(s):return ' '.join(str(s).casefold().split())
def words(s):return str(s).split()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def plan(z,n):
    with np.load(io.BytesIO(z.read(n)),allow_pickle=False) as q:return {k:q[k] for k in q.files}
def csv(z,n):return pd.read_csv(z.open(n),keep_default_na=False)
def freeze():
    assert not OUT.exists(),OUT
    OUT.mkdir(parents=True)
    design={
      'experiment':'Y8 length/mask strata','post_hoc':True,'frozen_before_reading_Y8_effects_at':now(),
      'requested_amendment':'The character-count difference L is taken over all word positions, not over the common mask, because the word-to-mask correspondence of ZuCo 2.0 cannot be recovered.',
      'reason_detail':'SemKey load_mat.py: raw sentence EEG resampled 500->128 Hz; mask[:int(raw_samples*128/500)] = 1, remaining positions padding. Y1b common=recipient_mask AND donor_mask is a time-sample mask, not aligned ordinal word positions. A word-to-time fixation map is required.',
      'primary_L':'mean absolute difference in Unicode character counts of whitespace words at matching ordinal positions across entire texts; Y1b same word count by design; Y1a may differ, use shared ordinals 0:min(nr,nd), report unmatched counts explicitly. No casefold before length.',
      'M':'agreement over all 1280 Boolean time positions: 1-(recipient_count+donor_count-2*intersection_count)/1280; report Jaccard as descriptive supplementary quantity. Y1a exact-mask M=1 -> no artificial tertiles and M coefficient unidentified.',
      'supplement_ZuCo1':'Use only exact subject/task/text, raw duration mapped to archived mask count, unique raw record, exact whitespace word correspondence, complete first-fixation matching for all recorded fixated words. Match first rawEEG fixation segment exactly against rawData on all 105 channels, nonunique match excluded; convert onset by floor(128*t/500). Include shared ordinal only if both first fixations lie within common valid prefix. Exclude unobserved/unrecoverable pairs and report coverage; no inference on excluded subset. Compare L_full and L_common by Pearson and Spearman on identical pairs, pooled and mapwise; high association is evidence of proxy concordance, not proof of equivalence or of no confounding.',
      'strata':'Separate pooled map-query tertiles for L_full and M; empirical linear quantiles 1/3,2/3; equal values remain in same bin (<=q1, q1<x<=q2, >q2); if ties leave empty bins report unestimable, never break ties by effect. L_common and L_full on same recovered subset analyzed separately; M on subset counted once.',
      'paired_effect':'Y1a and Y1b separately; direct_only existing real-minus-shuffle delta, primary 4way, secondary recipient_preference. No fresh inference, no changes to original donor map; all original maps retained. For a stratum average within each map then equal mean of maps with nonempty original stratum; low vs rest paired contrast uses maps with both groups.',
      'bootstrap':'5000 crossed dataset-subject x normalized recipient-reference bootstrap; fixed maps conditional, resample each cluster independently. Accept draws only if denominator >0 for every original included map; up to 100000 draws, report valid count; no CI if fewer than 5000. Same design for low-minus-others/other-minus-low difference, and regression. No familywise error adjustment.',
      'regression':'query delta ~ intercept + L + M (M expressed in percentage points; predictors centered). Fixed per-map observation weights 1/n_map, crossed recipient cluster bootstrap; constant/collinear M unidentifiable, report and drop only if constant (Y1a); no causal claim. Each metric separately.',
      'decision':'Original primary rule unchanged: low L tertile 95% CI lower >0 => dependence persists even at low L, cannot be explained by this measured proxy alone. If L coefficient CI lower >0, tertile means nondecreasing, and low L CI includes 0 => consistent with length contribution; otherwise inconclusive. M strata and regression are additional descriptive tests. Y1a, subset and L_common separately reported; no selection by effects.',
      'seed':SEED,'bootstrap_reps':BOOT,'source_sha256':{A.name:sha(A),B.name:sha(B),'y8.py':sha(__file__)},
      'raw_path_priority':['reading','reading','reading_full','semkey/datasets/ZuCo/ZuCo1'],
      'scientific_status':'exploratory/post-hoc; Y1 outputs known previously; Y8 outcomes not read by this script before design and cutoffs frozen'}
    write('design.json',design);log('DESIGN FROZEN',design['frozen_before_reading_Y8_effects_at'])
def get_inputs():
    with zipfile.ZipFile(A) as a,zipfile.ZipFile(B) as b:
        assert json.loads(a.read('COMPLETE.json')) and json.loads(b.read('COMPLETE.json'))
        ma=csv(a,'manifest.csv');mb=csv(b,'manifest.csv')
        pa=plan(a,'permutations.npz');pb=plan(b,'plan.npz')
        identity=json.loads(b.read('data_identity.json'))
    for m in (ma,mb):
        assert np.array_equal(m.position,np.arange(4512))
    for k in ('dataset','subject','task','uid','target'):
        assert ma[k].astype(str).tolist()==mb[k].astype(str).tolist(),k
    assert np.array_equal(pa['official_order'],pb['official_order']) and digest(pb['official_order'])==identity['order_sha256']
    assert np.array_equal(mb.word_count,[len(words(t)) for t in mb.target])
    assert digest(mb.word_count.to_numpy(dtype=int))==identity['word_count_sha256']
    mc=mb.mask_count.to_numpy(int);assert ((mc>0)&(mc<=TLEN)).all()
    assert pa['donors'].shape==pb['donors'].shape==(20,4512)
    assert np.array_equal(pb['seeds'],np.arange(20261218,20261238))
    assert pb['retained'].dtype==bool
    assert (pb['common_counts'][pb['retained']]==np.minimum(mc[None,:],mc[pb['donors']])[pb['retained']]).all()
    assert np.all(mc[pa['eligible']][None,:]==mc[pa['donors'][:,pa['eligible']]])
    assert all(np.array_equal(np.sort(x),np.arange(len(mc))) for x in np.concatenate([pa['donors'],pb['donors']]))
    tokenlens=[np.array([len(w) for w in words(t)],int) for t in mb.target]
    clusters=(mb.dataset.astype(str)+'|'+mb.subject.astype(str)).to_numpy()
    rr=mb.target.map(norm).to_numpy()
    records=[]
    for label,p,seeds in [('Y1a',pa,np.arange(312,332)),('Y1b',pb,pb['seeds'])]:
        for k,s in enumerate(seeds):
            ids=pa['eligible'] if label=='Y1a' else np.flatnonzero(pb['retained'][k])
            dp=p['donors'][k,ids];cm=mc[ids] if label=='Y1a' else pb['common_counts'][k,ids]
            for i,j,c in zip(ids,dp,cm):
                assert i!=j and rr[i]!=rr[j]
                assert mb.dataset[i]==mb.dataset[j] and mb.subject[i]==mb.subject[j] and mb.task[i]==mb.task[j]
                aa,bb=tokenlens[i],tokenlens[j];n=min(len(aa),len(bb));assert n>0
                if label=='Y1b':assert len(aa)==len(bb)
                l=float(np.mean(np.abs(aa[:n]-bb[:n])));un=len(aa)+len(bb)-2*n
                xor=int(mc[i]+mc[j]-2*c);m=1-xor/TLEN
                records.append(dict(source=label,seed=int(s),position=int(i),donor=int(j),dataset=mb.dataset[i],subject=clusters[i],reference=rr[i],task=mb.task[i],L_full=l,M=m,mask_jaccard=float(c/(mc[i]+mc[j]-c)),recipient_count=int(mc[i]),donor_count=int(mc[j]),common_count=int(c),n_shared_ordinals=n,n_unmatched_ordinals=un))
    d=pd.DataFrame(records);assert not d.duplicated(['source','seed','position']).any()
    log('MAP PAIRS',d.groupby('source').size().to_dict())
    return mb,pb,identity,d,tokenlens
def prefix_check(m,p,identity):
    # Identical archived mask hash and order; no model or GPU initialization.
    try:
        x=pd.read_pickle(DF)
        x=x.loc[x.phase=='test',['dataset','subject','task','text uid','mask']].iloc[p['official_order']].reset_index(drop=True)
        for k,kk in [('dataset','dataset'),('subject','subject'),('task','task'),('uid','text uid')]:
            assert x[kk].astype(str).tolist()==m[k].astype(str).tolist(),f'key mismatch {k}'
        raw=np.stack(x['mask'].map(np.asarray));assert np.isin(raw,[0,1]).all();mask=raw.astype(bool)
        assert mask.shape==(4512,TLEN) and digest(mask)==identity['mask_sha256']
        assert np.array_equal(mask.sum(1),m.mask_count.to_numpy())
        assert np.array_equal(mask,np.arange(TLEN)[None,:]<mask.sum(1)[:,None])
        write('mask_verification.json',dict(passed=True,shape=list(mask.shape),prefix=True,mask_sha256=digest(mask),source=str(DF)))
        log('MASK CHECK PASS: 1280 time samples, contiguous valid prefix')
        return True
    except Exception as e:
        write('mask_verification.json',dict(passed=False,error=repr(e),consequence='Primary L_full and archived M remain usable; no ZuCo1 fixation subset interpretation.'))
        log('MASK CHECK FAILED',repr(e));return False
def scalar(x):
    a=np.asarray(x,float).ravel()
    return float(a[0]) if a.size else 0.
def onset(w,R):
    rr=w.rawEEG
    if isinstance(rr,np.ndarray) and rr.dtype==object:
        if not rr.size:return None
        seg=np.asarray(rr.ravel()[0],float)
    else:seg=np.asarray(rr,float)
    if seg.ndim==1:
        if seg.size!=105:return None
        seg=seg[None,:]
    if seg.ndim!=2:return None
    if seg.shape[1]!=105:seg=seg.T
    if seg.shape[1]!=105 or not len(seg) or not np.isfinite(seg).all():return None
    match=[]
    for t in np.flatnonzero(R[0]==seg[0,0]):
        if t+len(seg)<=R.shape[1] and np.array_equal(R[:,t:t+len(seg)].T,seg):match.append(int(t))
    return match[0] if len(match)==1 else None
def raw_path(task,sub):
    typ=TASK[task];fn=f'results{sub}_{typ}.mat'
    paths=[H/r/'data/zuco1'/typ/fn for r in ('reading','reading','reading_full')]
    paths.append(H/'semkey/datasets/ZuCo/ZuCo1'/f'{task}-{typ}'/'Matlab_files'/fn)
    return next((p for p in paths if p.is_file()),None)
def reconstruct(m,d,verified):
    required=set(d.loc[d.dataset=='ZuCo1','position'])|set(d.loc[d.dataset=='ZuCo1','donor'])
    times={};summary=[];sources=[];stats=Counter()
    if not verified:
        write('fixation_recovery.json',dict(passed=False,reason='archived actual mask fingerprint/prefix not validated',required=len(required)))
        return times
    by=defaultdict(list)
    for i in sorted(required):by[(m.task[i],m.subject[i])].append(i)
    for (task,sub),ids in sorted(by.items()):
        p=raw_path(task,sub);local=Counter()
        log('FIXATION RECOVERY',task,sub,'required',len(ids),str(p))
        if p is None:
            for i in ids:summary.append(dict(position=i,status='raw_file_missing'))
            stats['raw_file_missing']+=len(ids);continue
        sources.append(dict(task=task,subject=sub,path=str(p),sha256=sha(p),size=p.stat().st_size))
        try:sentences=np.atleast_1d(sio.loadmat(p,squeeze_me=True,struct_as_record=False,variable_names=['sentenceData'])['sentenceData'])
        except Exception as e:
            log('RAW LOAD FAIL',repr(e))
            for i in ids:summary.append(dict(position=i,status='raw_load_error'))
            stats['raw_load_error']+=len(ids);continue
        lookup=defaultdict(list)
        for k,s in enumerate(sentences):
            if not hasattr(s,'rawData') or not hasattr(s,'content'):continue
            R=np.asarray(s.rawData)
            if R.ndim!=2 or R.shape[0]!=105:continue
            count=int(R.shape[1]*128/500)
            lookup[(norm(s.content),count)].append(k)
        for i in ids:
            key=(norm(m.target[i]),int(m.mask_count[i]));match=lookup[key]
            status='ok';info=dict(position=i)
            try:
                if len(match)!=1:status='no_unique_text_duration_match'
                else:
                    s=sentences[match[0]];R=np.asarray(s.rawData,float);ws=np.atleast_1d(s.word)
                    tokens=words(m.target[i])
                    if not np.isfinite(R).all() or R[-1].any():status='raw_eeg_not_semkey_eligible'
                    elif not all(hasattr(w,'content') for w in ws) or [norm(w.content) for w in ws]!=[norm(t) for t in tokens]:status='word_order_mismatch'
                    else:
                        on=np.full(len(ws),-1,int);miss=0
                        for wi,w in enumerate(ws):
                            if scalar(w.nFixations)>0:
                                t=onset(w,R)
                                if t is None:miss+=1
                                else:on[wi]=(t*128)//500
                        if miss:status='unresolved_first_fixation'
                        else:
                            assert np.all(on<=key[1]);times[i]=on;info.update(raw_sentence_index=int(match[0]),n_fixated=int((on>=0).sum()))
            except Exception as exc:
                times.pop(i,None);status='raw_sentence_parse_error';info['error']=repr(exc)
            summary.append(dict(**info,status=status));local[status]+=1
        stats.update(local);log('RECOVERY COUNTS',dict(local));del sentences
    pd.DataFrame(summary).to_csv(OUT/'fixation_recovery_rows.csv',index=False)
    write('raw_source_hashes.json',sources)
    write('fixation_recovery.json',dict(required=len(required),recovered=len(times),counts=dict(stats),definition='unique exact first fixation segment all channels, floor(128*t/500)'))
    np.savez_compressed(OUT/'recovered_onsets.npz',**{str(i):x for i,x in times.items()})
    return times
def add_common(d,times,tl):
    d=d.copy();l=[];n=[];reason=[]
    for row in d.itertuples():
        if row.dataset!='ZuCo1':l.append(np.nan);n.append(0);reason.append('not_ZuCo1');continue
        i,j=row.position,row.donor
        if i not in times or j not in times:l.append(np.nan);n.append(0);reason.append('fixations_unavailable');continue
        k=row.n_shared_ordinals;ri=times[i][:k];dj=times[j][:k]
        sel=(ri>=0)&(dj>=0)&(ri<row.common_count)&(dj<row.common_count)
        if not sel.any():l.append(np.nan);n.append(0);reason.append('no_both_first_fixations_in_common_prefix');continue
        l.append(float(np.abs(tl[i][:k]-tl[j][:k])[sel].mean()));n.append(int(sel.sum()));reason.append('ok')
    d['L_common']=l;d['n_common_words']=n;d['common_status']=reason
    return d
def thresholds(d):
    scopes={}
    for src in ('Y1a','Y1b'):
        a=d[d.source==src].copy()
        scopes[src+'_all']=(a,'L_full',True,True)
        b=a[a.L_common.notna()].copy()
        scopes[src+'_ZuCo1_matched_full']=(b,'L_full',False,False)
        scopes[src+'_ZuCo1_matched_common']=(b,'L_common',True,True)
    config={}
    for name,(a,lc,mask,reg) in scopes.items():
        info={'n_pairs':len(a),'n_maps':int(a.seed.nunique()),'L_column':lc,'M_strata':mask,'regression':reg,'thresholds':{}}
        for v in [lc]+(['M'] if mask else []):
            if not len(a):info['thresholds'][v]=None;continue
            x=a[v].to_numpy(float);q=np.quantile(x,[1/3,2/3]);bins=np.searchsorted(q,x,side='left')
            info['thresholds'][v]=dict(q1=float(q[0]),q2=float(q[1]),counts=[int((bins==i).sum()) for i in range(3)],constant=bool(np.ptp(x)==0))
        config[name]=info
    write('strata_thresholds.json',dict(frozen_at=now(),scopes=config,rule='ties stay in the lower bin; empty strata unestimable'))
    log('PREDICTOR THRESHOLDS FROZEN; next read paired outcomes')
    return scopes,config
def read_effects(d):
    out=[]
    for src,fp in [('Y1a',A),('Y1b',B)]:
        with zipfile.ZipFile(fp) as z:q=csv(z,'paired_queries.csv')
        q=q[(q.route=='direct_only')&q.metric.isin(METRICS)]
        assert not q.duplicated(['seed','position','metric']).any()
        q=q.pivot(index=['seed','position'],columns='metric',values='delta').reset_index();q['source']=src
        assert len(q)==int((d.source==src).sum()) and np.isfinite(q[list(METRICS)].to_numpy(float)).all()
        out.append(q)
    e=pd.concat(out,ignore_index=True)
    res=d.merge(e,on=['source','seed','position'],how='left',validate='one_to_one');assert len(res)==len(d) and res[list(METRICS)].notna().all().all()
    return res
def cluster_context(a):
    uniq=a[['position','subject','reference']].drop_duplicates().sort_values('position')
    assert not uniq.position.duplicated().any()
    lookup={i:j for j,i in enumerate(uniq.position)};idx=a.position.map(lookup).to_numpy(int)
    _,s=np.unique(uniq.subject,return_inverse=True);_,r=np.unique(uniq.reference,return_inverse=True)
    return idx,s,r,len(uniq)
def genweights(s,r,n,seed=SEED):
    rng=np.random.default_rng(seed);ns=int(s.max()+1);nr=int(r.max()+1)
    for start in range(0,100000,256):
        b=min(256,100000-start)
        sw=rng.multinomial(ns,np.full(ns,1/ns),size=b)
        rw=rng.multinomial(nr,np.full(nr,1/nr),size=b)
        yield (sw[:,s]*rw[:,r]).astype(float)
def sample_ci(fn,s,r,n):
    accum=[];size=0;drawn=0
    for w in genweights(s,r,n):
        y=fn(w);drawn+=len(w);y=y[np.all(np.isfinite(y.reshape(len(y),-1)),axis=1)] if len(y) else y
        if len(y):accum.append(y);size+=len(y)
        if size>=BOOT:break
    if size<BOOT:return None,size,drawn
    b=np.concatenate(accum)[:BOOT]
    return np.quantile(b,[.025,.975],axis=0),BOOT,drawn
def strata_effect(a,y,sel,contrast=None):
    # Fixed observed eligible maps; use all recipient cluster positions for bootstrap.
    idx,s,r,n=cluster_context(a);maps=np.sort(a.seed.unique());mi=np.searchsorted(maps,a.seed)
    def mats(mask):
        den=np.zeros((n,len(maps)));num=den.copy()
        np.add.at(den,(idx[mask],mi[mask]),1);np.add.at(num,(idx[mask],mi[mask]),y[mask]);return den,num
    d,v=mats(sel);active=d.sum(0)>0
    if contrast is not None:
        dd,vv=mats(contrast);active&=dd.sum(0)>0
    if not active.any():return dict(n_pairs=int(sel.sum()),n_maps=0,mean=None,ci_low=None,ci_high=None,n_boot=0,draws=0)
    d=d[:,active];v=v[:,active]
    if contrast is not None:dd=dd[:,active];vv=vv[:,active]
    def fn(w):
        de=w@d;nu=w@v;ok=(de>0).all(1)
        if contrast is not None:
            de2=w@dd;nu2=w@vv;ok&=(de2>0).all(1)
        z=np.full(len(w),np.nan)
        z[ok]=(nu[ok]/de[ok]).mean(1)
        if contrast is not None:z[ok]-=(nu2[ok]/de2[ok]).mean(1)
        return z
    pt=float(fn(np.ones((1,n)))[0]);ci,nb,drawn=sample_ci(fn,s,r,n)
    ans=dict(n_pairs=int((sel & active[mi]).sum()),n_maps=int(active.sum()),mean=pt,ci_low=None if ci is None else float(ci[0]),ci_high=None if ci is None else float(ci[1]),n_boot=nb,draws=drawn)
    if contrast is not None:ans['n_comparator_pairs']=int((contrast & active[mi]).sum())
    return ans
def regression(a,lc,metric):
    y=a[metric].to_numpy(float);l=a[lc].to_numpy(float);m=100*a.M.to_numpy(float)
    names=['intercept','L_chars','M_percentage_point'];X=np.column_stack([np.ones(len(a)),l-l.mean(),m-m.mean()])
    dropped=[]
    if np.ptp(m)==0:X=X[:,:2];dropped=['M_percentage_point'];names=names[:2]
    if np.ptp(l)==0:return dict(status='L_CONSTANT',M_unidentified=dropped)
    if np.linalg.matrix_rank(X)<X.shape[1]:return dict(status='RANK_DEFICIENT',M_unidentified=dropped)
    idx,s,r,n=cluster_context(a);w=1/a.seed.map(a.seed.value_counts()).to_numpy(float);k=X.shape[1]
    xx=np.zeros((n,k*k));xy=np.zeros((n,k))
    np.add.at(xx,idx,(X[:,:,None]*X[:,None,:]).reshape(-1,k*k)*w[:,None])
    np.add.at(xy,idx,X*y[:,None]*w[:,None])
    def fn(W):
        u=(W@xx).reshape(-1,k,k);v=W@xy
        z=np.full((len(W),k),np.nan);ok=np.linalg.matrix_rank(u)==k
        if ok.any():z[ok]=np.linalg.solve(u[ok],v[ok,:,None]).squeeze(-1)
        return z
    pt=fn(np.ones((1,n)))[0];ci,nb,drawn=sample_ci(fn,s,r,n)
    return dict(status='OK' if ci is not None else 'CI_UNAVAILABLE',n_pairs=len(a),n_maps=int(a.seed.nunique()),terms={name:dict(coef=float(pt[j]),ci_low=None if ci is None else float(ci[0,j]),ci_high=None if ci is None else float(ci[1,j])) for j,name in enumerate(names)},M_unidentified=dropped,centers=dict(L=float(l.mean()),M_pp=float(m.mean())),n_boot=nb,draws=drawn)
def finite(v):return float(v) if np.isfinite(v) else None
def correlations(d):
    results=[]
    for src in ('Y1a','Y1b'):
        a=d[(d.source==src)&d.L_common.notna()]
        for label,q in [('pooled',a),*[(str(s),g) for s,g in a.groupby('seed')]]:
            x=q.L_full.to_numpy();y=q.L_common.to_numpy()
            ok=len(x)>=3 and np.ptp(x)>0 and np.ptp(y)>0
            results.append(dict(source=src,map=label,n_pairs=len(q),n_recipients=int(q.position.nunique()),pearson=finite(np.corrcoef(x,y)[0,1]) if ok else None,spearman=finite(spearmanr(x,y).statistic) if ok else None))
    pd.DataFrame(results).to_csv(OUT/'L_proxy_correlations.csv',index=False)
    return results
def main():
    freeze();m,p,identity,d,tl=get_inputs()
    verified=prefix_check(m,p,identity)
    try:times=reconstruct(m,d,verified)
    except Exception as exc:
        write('fixation_recovery_failure.json',dict(error=repr(exc),note='Subset abandoned owing to unexpected recovery error; primary full analysis preserved.'))
        log('SUBSET RECOVERY FAILED',repr(exc));times={}
    d=add_common(d,times,tl)
    d.to_csv(OUT/'pair_predictors.csv',index=False)
    cov=d.groupby(['source','dataset','common_status']).size().reset_index(name='n_pairs')
    cov.to_csv(OUT/'pair_recovery_coverage.csv',index=False)
    corr=correlations(d);scopes,conf=thresholds(d)
    e=read_effects(d)
    e[['source','seed','position',*METRICS]].to_csv(OUT/'paired_direct_effects.csv',index=False)
    strata=[];regs=[];decisions=[]
    for name,(a,lc,withM,withReg) in scopes.items():
        log('ANALYZING',name,len(a))
        if not len(a):continue
        a=a.merge(e[['source','seed','position',*METRICS]],on=['source','seed','position'],validate='one_to_one')
        for met in METRICS:
            y=a[met].to_numpy(float);rr=None
            if withReg:
                rr=regression(a,lc,met);regs.append(dict(scope=name,metric=met,**rr))
                write('regressions.json',regs)
            for var in [lc]+(['M'] if withM else []):
                t=conf[name]['thresholds'][var];x=a[var].to_numpy(float);bins=np.searchsorted([t['q1'],t['q2']],x,side='left')
                rs=[]
                for j,gn in enumerate(('low','middle','high')):
                    if t['constant']:
                        rec=dict(n_pairs=0,n_maps=0,mean=None,ci_low=None,ci_high=None,n_boot=0,draws=0,status='CONSTANT_NO_TERTILES')
                    else:rec=strata_effect(a,y,bins==j)
                    row=dict(scope=name,metric=met,predictor=var,stratum=gn,**rec)
                    rs.append(row);strata.append(row)
                if not t['constant']:
                    for xx,yy,label in [(bins==0,bins>0,'low_minus_rest'),(bins>0,bins==0,'rest_minus_low')]:
                        strata.append(dict(scope=name,metric=met,predictor=var,stratum=label,**strata_effect(a,y,xx,yy)))
                pd.DataFrame(strata).to_csv(OUT/'strata_effects.csv',index=False)
                if met=='4way' and var==lc:
                    low,mid,hi=rs;status='INCONCLUSIVE'
                    slope=None if rr is None else rr.get('terms',{}).get('L_chars')
                    if low['ci_low'] is not None and low['ci_low']>0:status='LOW_L_POSITIVE_PROXY_ONLY_INSUFFICIENT'
                    elif low['ci_low'] is not None and low['ci_low']<=0<=low['ci_high'] and slope and slope['ci_low'] is not None and slope['ci_low']>0 and all(v['mean'] is not None for v in rs) and low['mean']<=mid['mean']<=hi['mean']:status='CONSISTENT_WITH_LENGTH_CONTRIBUTION'
                    decisions.append(dict(scope=name,L=var,status=status,low_ci=[low['ci_low'],low['ci_high']],note='Measured L proxy, not proof of no lexical/length confound.'))
    pd.DataFrame(strata).to_csv(OUT/'strata_effects.csv',index=False)
    write('regressions.json',regs)
    write('summary.json',dict(scope_counts=conf,correlations=corr,decisions=decisions,mask_verified=verified,fixation_rows_recovered=len(times),limitations='Y1a M constant; ZuCo2 common-word timing unavailable; recovered ZuCo1 subset conditional and proxy only; no causal inference; fixed maps and exploratory multiple intervals.'))
    write('COMPLETE.json',dict(execution_status='COMPLETE',full_L_M_completed=True,ZuCo1_common_L_pairs=int(d.L_common.notna().sum()),ZuCo1_subset_status='COMPLETED_WITH_REPORTED_COVERAGE' if d.L_common.notna().any() else 'UNAVAILABLE',scientific_validation='PENDING'))
    log('Y8 COMPLETE')
if __name__=='__main__':main()
