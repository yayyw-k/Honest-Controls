"""Y11: post-hoc cross-corpus word-probe audit. No generator training."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import ast, csv, hashlib, json, pickle, shutil, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
import r9word_original as r
import y4 as y4

H=_paths.WORK
OUT=H/'followup/ZuCo2_probe_Y11'
SRC=_paths.ZUCO2_PICKLE
OLD=SRC.with_name('task2-NR-dataset.pickle')
LOCAL=H/'reading/features/NR_ZAB.pkl'
BART=_paths.HF_HUB/'models--facebook--bart-base/snapshots/aadd2ab0ae0c8268c7c9693540e9904811f36177'
EA4=H/'followup/EA_followup_1214/EA4_aligned_1215/designs/seed42'
P=('train','val','test'); SEEDS=(42,123,312); RHO=.003; S_RHO=.03
BANDS=('t1','t2','a1','a2','b1','b2','g1','g2'); MEAS=('FFD','GD','TRT')
N=2520; BOOT=5000
sha=r.sha; write=r.write
def log(*x): print(*x,flush=True)
def normtext(s): return ' '.join(str(s).casefold().split())
def word(s): return str(s).lower().strip()
def load(p):
    with p.open('rb') as f:return pickle.load(f)
def feature(w):
    if not float(w['nFixations'])>0:return np.full(N,np.nan,np.float32)
    e=w['word_level_EEG']; a=[]
    for m in MEAS:
        for b in BANDS:
            x=np.asarray(e[m][f'{m}_{b}'],np.float32).ravel()
            if x.size!=105:return np.full(N,np.nan,np.float32)
            a.append(x)
    x=np.concatenate(a);x[~np.isfinite(x)]=np.nan
    return x
def verify_reference():
    # Compare the shared v1 export to separately extracted v1 NR, by subject,
    # exact normalized text and unambiguous word; no result-dependent selection.
    d=load(OLD); local=load(LOCAL)
    a=defaultdict(list);b=defaultdict(list)
    for s in d['ZAB']:
        if isinstance(s,dict):a[normtext(s['content'])].append(s)
    for s in local:
        if isinstance(s,dict):b[normtext(s['text'])].append(s)
    count=bad=0
    for t in sorted(a.keys()&b.keys()):
        if len(a[t])!=1 or len(b[t])!=1:continue
        ss=a[t][0];ll=b[t][0]
        wa=defaultdict(list);wb=defaultdict(list)
        for w in ss['word']:wa[word(w['content'])].append(w)
        for w in ll['words']:wb[word(w['w'])].append(w)
        for k in wa.keys()&wb.keys():
            if len(wa[k])!=1 or len(wb[k])!=1:continue
            x=feature(wa[k][0]);y=np.asarray(wb[k][0]['eeg'],np.float32).ravel()
            if y.size!=N or not np.isfinite(x).any() or not np.isfinite(y).any():continue
            y[~np.isfinite(y)]=np.nan;count+=1
            bad+=int(not np.array_equal(x,y,equal_nan=True))
    report=dict(matched_unique_observed_words=count,nonidentical_float32=bad,shared_v1_sha256=sha(OLD),local_v1_sha256=sha(LOCAL))
    write(OUT/'feature_reference_check.json',report);log('REFERENCE CHECK',report)
    assert count>=100 and bad==0,'Shared export not verified against original NR features; stop, do not substitute.'
def prepare():
    d=load(SRC);assert len(d)==18
    rows=[];stats=Counter();subjects=Counter()
    for s,ss in sorted(d.items()):
        for row in ss:
            stats['sentence_records']+=1
            if not isinstance(row,dict):stats['missing_sentence']+=1;continue
            text=str(row['content']);tokens=[word(t) for t in text.split()]
            allw=[word(t) for t in row['word_tokens_all']]
            mask=[word(t) for t in row['word_tokens_with_mask']]
            fixed=[word(t) for t in row['word_tokens_has_fixation']]
            ww=row['word']
            if not tokens or tokens!=allw or len(mask)!=len(tokens):
                stats['text_slot_mismatch']+=1;continue
            on=np.array([a==b for a,b in zip(tokens,mask)],bool)
            if [t for t,o in zip(tokens,on) if o]!=fixed or fixed!=[word(w['content']) for w in ww]:
                stats['fixation_slot_mismatch']+=1;continue
            x=np.full((len(tokens),N),np.nan,np.float32)
            for j,w in zip(np.flatnonzero(on),ww):x[j]=feature(w)
            ob=np.isfinite(x).any(1)
            stats['slots']+=len(x);stats['observed_slots']+=int(ob.sum())
            rows.append(dict(subject=s,text=text,eeg=x,observed=ob,length=len(x)));subjects[s]+=1
    del d
    write(OUT/'data_inventory.json',dict(counts=dict(stats),subjects=dict(subjects)))
    log('DATA INVENTORY',stats,subjects)
    assert len(subjects)==18 and len(rows)>3000 and stats['observed_slots']>10000
    texts=sorted({normtext(q['text']) for q in rows});rng=np.random.default_rng(42);order=rng.permutation(len(texts))
    n=len(texts);a=int(.7*n);b=int(.85*n)
    split={p:[texts[i] for i in ids] for p,ids in zip(P,(order[:a],order[a:b],order[b:]))}
    lookup={t:p for p in P for t in split[p]};assert len(lookup)==n
    data={p:[] for p in P}
    for q in rows:data[lookup[normtext(q['text'])]].append(q)
    del rows
    write(OUT/'split.json',split)
    donors={};rng=np.random.default_rng(42)
    for p in P:
        rr=data[p];groups=defaultdict(list)
        for i,q in enumerate(rr):groups[q['subject'],q['length']].append(i)
        ids=[];mp=[]
        for i,q in enumerate(rr):
            cand=[j for j in groups[q['subject'],q['length']] if normtext(rr[j]['text'])!=normtext(q['text'])]
            if cand:ids.append(i);mp.append(int(rng.choice(cand)))
        assert ids
        donors[p]=(ids,mp)
        log('SPLIT',p,len(rr),'donor eligible',len(ids),'unique texts',len(split[p]))
    # Original fitting and normalization (training rows only; all finite entries).
    assert sha(r.S)=='3099f2d2c37cb58e074158b18cb35420a06cde91459860368af4a66bc0a9ab74'
    tree=ast.parse(r.S.read_text());fs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('fit_stats','normalize')]
    ns={'np':np,'data':data};exec(compile(ast.Module(body=fs,type_ignores=[]),str(r.S),'exec'),ns)
    mu,sd=ns['fit_stats']('eeg',N);normalize=ns['normalize']
    freq=Counter(word(t) for i in donors['train'][0] for t,o in zip(data['train'][i]['text'].split(),data['train'][i]['observed']) if o)
    vocab=sorted(freq);ix={w:i for i,w in enumerate(vocab)}
    from transformers import BartForConditionalGeneration,BartTokenizerFast
    tok=BartTokenizerFast.from_pretrained(str(BART),local_files_only=True)
    model=BartForConditionalGeneration.from_pretrained(str(BART),local_files_only=True).eval()
    with torch.no_grad():
        emb=model.get_input_embeddings().weight.detach()
        ids=tok([' '+v for v in vocab],add_special_tokens=False)['input_ids'];assert all(ids)
        E=np.stack([emb[q].mean(0).numpy() for q in ids]).astype(float)
    del model,emb
    assert E.shape==(len(vocab),768) and np.isfinite(E).all()
    old= json.loads((EA4/'design.json').read_text())
    oldE=np.load(EA4/'vocab_embeddings.npy',allow_pickle=False);assert sha(EA4/'vocab_embeddings.npy')==old['vocab_embeddings_sha256']
    oi={v:i for i,v in enumerate(old['vocabulary'])}
    overlap=[v for v in vocab if v in oi]
    assert len(overlap)>100 and np.allclose(E[[ix[v] for v in overlap]],oldE[[oi[v] for v in overlap]],atol=1e-6,rtol=1e-6),'BART embedding replay mismatch'
    zz=np.load(EA4/'alignment_parameters.npz',allow_pickle=False)
    Q=zz['Q'].astype(float).copy();projection=zz['projection']
    assert Q.shape==(768,N) and projection.shape==(768,N)
    assert hashlib.sha256(projection.tobytes()).hexdigest()==old['projection_sha256']
    # EA4 may zero disabled channels in Q. Recompute right inverse from verified
    # original projection BEFORE fitting the new corpus-specific finite mask.
    Q=np.linalg.solve(projection.astype(float)@projection.astype(float).T,projection.astype(float))
    assert np.linalg.norm(Q@projection.T-np.eye(768))/np.sqrt(768)<1e-6
    write(OUT/'vocabulary.json',dict(vocabulary=vocab,train_word_frequency=dict(freq),old_embedding_overlap=len(overlap),embedding_sha256=hashlib.sha256(E.tobytes()).hexdigest(),projection_sha256=old['projection_sha256']))
    # Per split: flat all trials, with recipient/donor full and selected indices.
    S={}
    for p in P:
        rr=data[p];offs=np.r_[0,np.cumsum([q['length'] for q in rr])];X=[];F=[];D=[];L=[];LP=[]
        for q in rr:
            tokens=[word(t) for t in q['text'].split()];n=len(tokens);pos=np.arange(n)
            base=np.column_stack(([len(t) for t in tokens],np.log1p([freq[t] for t in tokens]),pos))
            des=np.ones((n,13))
            for k,lag in enumerate((-1,0,1)):
                j=pos+lag;ok=(j>=0)&(j<n);block=np.zeros((n,4));block[ok,:3]=base[j[ok]];block[ok,3]=1;des[:,1+4*k:5+4*k]=block
            lab=np.array([ix.get(t,-1) for t in tokens]);on=(lab>=0)&q['observed']
            lab[~on]=-1
            X.append(normalize(q['eeg'],mu,sd));F.append(np.isfinite(q['eeg']));D.append(des*on[:,None]);L.append(lab)
            LP.append(np.column_stack(([len(t) for t in tokens],np.full(n,n),pos,pos/max(1,n-1))))
        X=np.concatenate(X);F=np.concatenate(F);D=np.concatenate(D);L=np.concatenate(L);LP=np.concatenate(LP)
        ri=[];di=[];fullr=[];fulld=[];G=[];T=[];sub=[];mapping=[]
        for i,j in zip(*donors[p]):
            a=np.arange(offs[i],offs[i+1]);b=np.arange(offs[j],offs[j+1]);assert len(a)==len(b)
            fullr.extend(a);fulld.extend(b)
            ok=L[a]>=0
            if not ok.any():continue
            G.extend([len(T)]*int(ok.sum()));T.append(rr[i]['text']);sub.append(rr[i]['subject']);ri.extend(a[ok]);di.extend(b[ok]);mapping.append([i,j])
        S[p]=dict(X=X,F=F,D=D,L=L,LP=LP,ri=np.array(ri),di=np.array(di),fr=np.array(fullr),fd=np.array(fulld),G=np.array(G),T=np.array(T),sub=np.array(sub),mapping=np.array(mapping),offsets=offs)
        assert len(ri)>0
        log('PREPARED',p,len(ri),'query groups',len(T))
    del data
    np.savez_compressed(OUT/'donor_split_index.npz',**{p+'_'+k:S[p][k] for p in P for k in ('mapping','offsets','ri','di','G','T','sub')})
    return S,E,Q,vocab,freq
def moments(x,c,amp):
    # chunked accumulation of moments with population variance, no temporary float64 full matrix
    sx=np.zeros(N);xx=sx.copy();sc=sx.copy();cc=sx.copy();xc=sx.copy()
    for i in range(0,len(x),2048):
        a=x[i:i+2048].astype(float);b=c[i:i+2048].astype(float)*amp
        sx+=a.sum(0);xx+=(a*a).sum(0);sc+=b.sum(0);cc+=(b*b).sum(0);xc+=(a*b).sum(0)
    n=len(x);vx=float(np.mean(xx/n-(sx/n)**2));vj=float(np.mean(cc/n-(sc/n)**2));cov=float(np.mean(xc/n-sx*sc/n**2))
    return dict(base_variance=vx,component_variance=vj,covariance=cov,component_ratio=vj/(vx+vj),combined_variance_ratio=vj/(vx+vj+2*cov))
def make_codes(S,E,Q):
    tr=S['train'];i=tr['fr'];i=i[tr['L'][i]>=0];dt=tr['D'][i];et=E[tr['L'][i]]
    beta=np.linalg.lstsq(dt,et,rcond=1e-10)[0];K=et-dt@beta
    finite=tr['F'][i];_,inv=np.unique(np.packbits(finite,axis=0).T.copy(),axis=0,return_inverse=True);inv=inv.reshape(-1)
    W=np.zeros((13,N));disabled=[]
    for g in np.unique(inv):
        cols=np.flatnonzero(inv==g);ok=finite[:,cols[0]]
        if not ok.any():Q[:,cols]=0;disabled.extend(cols.tolist());continue
        W[:,cols]=np.linalg.lstsq(dt[ok],K[ok],rcond=1e-10)[0]@Q[:,cols]
    counts=np.bincount(tr['L'][tr['ri']],minlength=len(E)).astype(float);w=counts/counts.sum();km=w@E;ks=np.sqrt(w@(E-km)**2)
    tab,rnghash=y4.code_table('S','sign',(E-km)/np.maximum(ks,1e-12),counts)
    er=np.random.default_rng(y4.EPS_SEED)
    codes={k:{} for k in ('linear','S')}
    cross=np.zeros((13,N));dn=jn=0
    for p in P:
        q=S[p];l=q['L'];c=np.zeros(q['X'].shape,np.float32);s=np.zeros_like(c);eps=er.choice(np.array([-1.,1.]),size=len(l))
        on=np.flatnonzero(l>=0)
        for ids in np.array_split(on,max(1,(len(on)+2047)//2048)):
            if not len(ids):continue
            d=q['D'][ids];k=E[l[ids]]-d@beta
            c[ids]=((k@Q-d@W)*q['F'][ids]).astype(np.float32)
            s[ids]=(tab[l[ids]]*eps[ids,None]*q['F'][ids]).astype(np.float32)
        codes['linear'][p]=c;codes['S'][p]=s
    ci=codes['linear']['train'][i].astype(float);orth=float(np.linalg.norm(dt.T@ci)/max(np.linalg.norm(dt)*np.linalg.norm(ci),1e-20));assert orth<1e-6,orth
    diag={}
    for k,rho in [('linear',RHO),('S',S_RHO)]:
        x=tr['X'][tr['fr']];c=codes[k]['train'][tr['fr']];st=moments(x,c,1.)
        amp=float(np.sqrt(rho/(1-rho)*st['base_variance']/st['component_variance']));del x,c
        diag[k]=dict(rho=rho,amplitude=amp,partitions={})
        for p in P:
            q=S[p];diag[k]['partitions'][p]={}
            for mode,full,selected in [('eeg','fr','ri'),('shuffle','fd','di')]:
                diag[k]['partitions'][p][mode]={}
                for scope,idx in [('full',q[full]),('selected',q[selected])]:
                    diag[k]['partitions'][p][mode][scope]=moments(q['X'][idx],codes[k][p][idx],amp)
        assert abs(diag[k]['partitions']['train']['eeg']['full']['component_ratio']-rho)<5e-5
    write(OUT/'dose.json',dict(diagnostics=diag,linear_train_nuisance_cross_norm=orth,disabled_features=disabled,S_rng_hash=rnghash))
    return codes,diag
def transform(X,D,resid):
    if not resid:return X,None
    b=np.linalg.lstsq(D['train'],X['train'],rcond=1e-10)[0]
    return {p:X[p]-D[p]@b for p in P},b
def weights(q):
    _,si=np.unique(q['sub'],return_inverse=True);_,ti=np.unique([normtext(t) for t in q['T']],return_inverse=True)
    rng=np.random.default_rng(20261215);ws=[np.ones(len(si))]
    while len(ws)<BOOT+1:
        w=np.bincount(rng.integers(si.max()+1,size=si.max()+1),minlength=si.max()+1)[si]*np.bincount(rng.integers(ti.max()+1,size=ti.max()+1),minlength=ti.max()+1)[ti]
        if w.sum():ws.append(w)
    return np.asarray(ws,float)
def main():
    assert not OUT.exists(),OUT;OUT.mkdir()
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    design=dict(experiment='Y11',post_hoc=True,source=str(SRC),split='unique casefold+whitespace normalized sentence, seed42 70/15/15; no heldout fitting',seeds=SEEDS,code='EA4 BART768 train-only nuisance residual, reused verified projection right inverse and corpus-specific finite-mask correction',linear_rho=RHO,S_rho=S_RHO,S_definition='Y4 S fixed sign code, train-statistics, 3% Y4 gate dose',gates='linear matched test top1>=.95 and shuffled oracle-minus-chance crossed CI includes zero per probe/preprocessing/seed (X4). S diagnostic separately: val MLP>=.80 and ridge<=chance+.05 at rho3%, plus test paired gap; not used to reinterpret failed linear gates',margin_pp=2,strict_margin='CI wholly inside ±.02 only if all three seeds passed linear sensitivity',inputs=['eeg','shuffle','length_position'],ET='ET scalars not available, not required by Y11; no fabricated values',alignment='word_tokens_all must match whitespace split; word_tokens_with_mask and fixed token and word lists must agree; rejected rows counted',nuisance='13 R9 lexical covariates lag -1/0/+1 length/log train frequency/position/presence plus intercept; fit on observed known eligible train slots',boot='5000 paired crossed subject and normalized reference with training seed resampling; fixed donor and split; no multiplicity adjustment',files={p.name:sha(p) for p in (Path(__file__),Path(r.__file__),Path(y4.__file__))})
    write(OUT/'design.json',design)
    write(OUT/'source_hashes.json',dict(zuco2=sha(SRC),original_train=sha(r.S),EA4_alignment=sha(EA4/'alignment_parameters.npz')))
    verify_reference()
    S,E,Q,vocab,freq=prepare();codes,diag=make_codes(S,E,Q)
    D={p:S[p]['D'][S[p]['ri']] for p in P};L={p:S[p]['L'][S[p]['ri']] for p in P}
    Y={p:E[L[p]] for p in P};g=S['test']['G'];W=weights(S['test']);ng=len(S['test']['T'])
    length=np.array([len(v) for v in vocab],float);f=np.log1p([freq[v] for v in vocab])
    # Same within-sentence tie policy; dynamic group count rather than original 602.
    h0,v0,nn=r.within(Y['test'],Y['test'],g);valid=v0;chance=np.where(valid,1/np.maximum(nn[g],1),0)
    den=np.bincount(g,weights=valid,minlength=ng);ok=(W@den)>0
    assert ok[0];W=W[ok]
    # Preserve requested 5000 nonempty-valid replicates by replacing invalid draws deterministically.
    assert len(W)==BOOT+1, 'bootstrap draw with zero valid slots; inspect'
    def evalhit(pred,yy,p='test'):
        gg=S[p]['G'];h,v,n=r.within(pred,yy,gg);ch=np.where(v,1/np.maximum(n[gg],1),0)
        if p!='test':return float(h[v].mean()),float(ch[v].mean())
        assert np.array_equal(v,valid)
        q=np.bincount(g,weights=h*v,minlength=ng);b=W@q/(W@den)
        c=W@np.bincount(g,weights=ch,minlength=ng)/(W@den)
        return h,b,c
    rows=[];sens=[];hits={};flags={};sg=[]
    def ci(z):return np.quantile(z[1:],[.025,.975]).tolist()
    def runfit(probe,x,y,seed):
        return y4.ridge(x,y) if probe=='ridge' else y4.mlp(x,y,seed)
    def dumpcsv(name,rs):
        if not rs:return
        with (OUT/name).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=sorted({k for v in rs for k in v}));wr.writeheader();wr.writerows(rs)
    for resid in (False,True):
        yy,by=transform(Y,D,resid)
        base={mode:{p:S[p]['X'][S[p][idx]] for p in P} for mode,idx in [('eeg','ri'),('shuffle','di')]}
        for name in ('linear','S'):
            amp=diag[name]['amplitude'];code={mode:{p:base[mode][p]+amp*codes[name][p][S[p][idx]] for p in P} for mode,idx in [('eeg','ri'),('shuffle','di')]}
            for probe in ('ridge','mlp'):
                seeds=(42,) if probe=='ridge' else SEEDS
                records={}
                for mode in ('eeg','shuffle'):
                    x,_=transform(code[mode],D,resid)
                    for seed in seeds:
                        log('RUNNING GATE',name,resid,probe,seed,mode)
                        pred,sel=runfit(probe,x,yy,seed);h,b,c=evalhit(pred['test'],yy['test']);vt,vc=evalhit(pred['val'],yy['val'],'val')
                        tag=f'{name}_{int(resid)}_{probe}_{seed}_{mode}'
                        write(OUT/(tag+'_selection.json'),sel)
                        records[seed,mode]=dict(top1=float(b[0]),chance=float(c[0]),shuffle_minus_chance_ci=ci(b-c),val_top1=vt,val_chance=vc)
                        hits[('gate',name,resid,probe,seed,mode)]=b
                        log('FINISHED GATE',tag,records[seed,mode])
                    del x
                for seed in seeds:
                    a,b=records[seed,'eeg'],records[seed,'shuffle'];gap=hits['gate',name,resid,probe,seed,'eeg']-hits['gate',name,resid,probe,seed,'shuffle']
                    passed=a['top1']>=.95 and b['shuffle_minus_chance_ci'][0]<=0<=b['shuffle_minus_chance_ci'][1]
                    if name=='linear':
                        for s in (SEEDS if probe=='ridge' else (seed,)):flags[resid,probe,s]=bool(passed)
                    row=dict(code=name,resid=resid,probe=probe,seed=seed,eeg_top1=a['top1'],shuffle_top1=b['top1'],chance=b['chance'],shuffle_ci_low=b['shuffle_minus_chance_ci'][0],shuffle_ci_high=b['shuffle_minus_chance_ci'][1],val_eeg_top1=a['val_top1'],val_chance=a['val_chance'],gap=float(gap[0]),gap_ci_low=ci(gap)[0],gap_ci_high=ci(gap)[1],linear_gate_passed=bool(passed) if name=='linear' else None)
                    sens.append(row);dumpcsv('sensitivity.csv',sens)
                del records
            del code
        for name,xx in [('eeg',base['eeg']),('shuffle',base['shuffle']),('length_position',{p:S[p]['LP'][S[p]['ri']] for p in P})]:
            x,_=transform(xx,D,resid)
            for probe in ('ridge','mlp'):
                seeds=(42,) if probe=='ridge' else SEEDS
                for seed in seeds:
                    log('RUNNING NATURAL',resid,probe,seed,name)
                    pred,sel=runfit(probe,x,yy,seed);pr=pred['test'];h,b,c=evalhit(pr,yy['test'])
                    rank,vhit=r.rank_vocab(pr,L['test'],E,D['test'],by,length,f)
                    tag=f'{name}_{int(resid)}_{probe}_{seed}';write(OUT/(tag+'_selection.json'),sel)
                    rr=1-float(((pr-yy['test'])**2).sum())/float(((yy['test']-yy['test'].mean(0))**2).sum())
                    row=dict(input=name,resid=resid,probe=probe,seed=seed,top1=float(b[0]),chance=float(c[0]),ci_low=ci(b)[0],ci_high=ci(b)[1],r2=rr,vocab_mean_rank=float(rank.mean()),vocab_top1=float(vhit.mean()),sensitivity_passed=flags[resid,probe,seed])
                    rows.append(row);dumpcsv('results.csv',rows)
                    for s in (SEEDS if probe=='ridge' else (seed,)):hits['natural',resid,probe,s,name]=b
                    # Per-query sufficient statistics, no full feature/weight dump.
                    qq=[dict(query_index=j,subject=str(S['test']['sub'][j]),reference=str(S['test']['T'][j]),n_valid=int(den[j]),hit_sum=float(h[(g==j)&valid].sum()),chance_sum=float(chance[g==j].sum()),squared_error=float(((pr[g==j]-yy['test'][g==j])**2).sum())) for j in range(ng)]
                    dumpcsv(tag+'_query_stats.csv',qq);log('FINISHED NATURAL',row)
            del x
        del base
    ix=np.random.default_rng(20261217).integers(3,size=(BOOT,3));cols=np.arange(1,BOOT+1)[:,None];contr=[]
    for resid in (False,True):
        for probe in ('ridge','mlp'):
            passall=all(flags[resid,probe,s] for s in SEEDS)
            for right in ('shuffle','length_position'):
                d=np.stack([hits['natural',resid,probe,s,'eeg']-hits['natural',resid,probe,s,right] for s in SEEDS]);bs=d[ix,cols].mean(1);lo,hi=np.quantile(bs,[.025,.975])
                decision='sensitivity_unconfirmed' if not passall else 'inside_margin' if lo>-.02 and hi<.02 else 'outside_or_inconclusive'
                contr.append(dict(probe=probe,resid=resid,contrast='eeg-'+right,mean=float(d[:,0].mean()),ci_low=float(lo),ci_high=float(hi),all_seed_sensitivity_passed=passall,decision=decision if right=='shuffle' else None))
    dumpcsv('contrasts.csv',contr)
    for resid in (False,True):
        sr=next(x for x in sens if x['code']=='S' and x['resid']==resid and x['probe']=='ridge')
        sm=[x for x in sens if x['code']=='S' and x['resid']==resid and x['probe']=='mlp']
        sg.append(dict(resid=resid,all_seed_val_gate=bool(sr['val_eeg_top1']<=sr['val_chance']+.05 and all(m['val_eeg_top1']>=.8 for m in sm)),ridge_test_gap=sr['gap'],mlp_test_gaps=[m['gap'] for m in sm],note='S diagnostic only; no replacement of X4 linear gate'))
    write(OUT/'summary.json',dict(design=design,results=rows,sensitivity=sens,S_diagnostic=sg,contrasts=contr,scientific_validation='PENDING'))
    write(OUT/'COMPLETE.json',dict(execution_status='COMPLETE',natural_fits=len(rows),gate_pairs=len(sens),scientific_validation='PENDING'))
    log('Y11 COMPLETE')
if __name__=='__main__':main()
