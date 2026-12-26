import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1])); import paths as _paths
import argparse, csv, json, os, hashlib, math
from pathlib import Path
import numpy as np

HOME=_paths.WORK; OLD=HOME/'listening_v1'; PREV=HOME/'listening_remaining'; OUT=HOME/'followup'

def json_default(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x).__name__)

def write(p,d):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2,allow_nan=False,default=json_default)); t.replace(p)
def read(p): return json.loads(Path(p).read_text())
def ratio():
    result={}; gen=np.random.default_rng(20261213)
    for direction in ('fwd','rev'):
        d=read(PREV/'R3'/direction/'summary.json'); result[direction]={}
        for kind in ('ZA_perp','ZB'):
            q=d[kind]['real']; x=q['delta_r2']['subject']; y=q['r2_m0']['subject']; assert set(x)==set(y)
            ids=sorted(x); a=np.array([x[s] for s in ids]); b=np.array([y[s] for s in ids]); assert np.isfinite(a).all() and np.isfinite(b).all()
            ix=gen.integers(0,len(a),(5000,len(a))); den=b[ix].mean(1); good=den>1e-12
            result[direction][kind]={'subjects':ids,'delta':a.tolist(),'baseline':b.tolist(),'ratio':float(a.mean()/b.mean()) if b.mean()>1e-12 else None,'ci95':np.quantile(a[ix].mean(1)/den,[.025,.975]).tolist() if good.all() else None,'invalid_denominator_draws':int((~good).sum())}
    for kind in ('ZA_perp','ZB'):
        x=result['fwd'][kind]; y=result['rev'][kind]
        # Mapping is inherited from original audio.py PAIRS, NOT inferred from equal labels.
        import ast
        tree=ast.parse((_paths.code('audio.py')).read_text())
        pairs=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PAIRS' for t in n.targets))
        f=dict(zip(x['subjects'],x['delta'])); r=dict(zip(y['subjects'],y['delta'])); assert set(pairs)<=set(f) and set(pairs.values())<=set(r) and len(set(pairs.values()))==len(pairs)
        fs=[s for s in f if s not in pairs]; rs=[s for s in r if s not in pairs.values()]; a=np.array([f[s] for s in pairs]); b=np.array([r[s] for s in pairs.values()]); u=np.array([f[s] for s in fs]+[r[s] for s in rs]); obs=np.mean(list(f.values()))-np.mean(list(r.values())); g=np.random.default_rng(20261213); null=[]
        for _ in range(20000):
            flip=g.integers(0,2,len(a)).astype(bool); q=g.permutation(u); null.append((np.where(flip,b,a).sum()+q[:len(fs)].sum())/len(f)-(np.where(flip,a,b).sum()+q[len(fs):].sum())/len(r))
        fv=np.array(list(f.values())); rv=np.array(list(r.values())); pooled=np.sqrt(((len(fv)-1)*fv.var(ddof=1)+(len(rv)-1)*rv.var(ddof=1))/(len(fv)+len(rv)-2)); x['forward_reverse_test']={'status':'conditional_fixed_score_partial_pairing','paired_subject_mapping':pairs,'mean_difference':float(obs),'p_one_sided':float((1+np.count_nonzero(np.array(null)>=obs-1e-15))/20001),'p_two_sided':float((1+np.count_nonzero(np.abs(null)>=abs(obs)-1e-15))/20001),'cohen_d_descriptive':float(obs/pooled) if pooled>0 else None,'limitations':'Original audio.py mapping; exchangeability of unmatched groups assumed, shared templates not re-estimated; not population inference. Historical independent-group p may differ.'}
    write(OUT/'R3/relative_ratio_of_means.json',result)

def experiment(stage,start,stop,variant):
    import sys
    sys.path.insert(0,str(_paths.code('remaining.py').parent))
    import remaining as m
    import torch
    ss0,raw,F,cov,_=m.load('fwd'); ss=ss0[3:]; assert len(ss)==16 and len(ss0)==19
    A_full={r:m.lagged(f) for r,f in F.items()}; C=m.candidates(cov)
    if stage=='R1':
        cal=m.crop({s:raw[s] for s in ss0[:3]}); refs_cal=m.make_refs(ss0[:3],2,m.SEED)
        taus_cal=np.asarray(m.score(m.emb(cal),refs_cal,C)['tau_indices']).tolist(); del cal
        refs=m.make_refs(ss,len(ss)-1,m.SEED); reg=m.Ridge(A_full,m.DEV); P={}; alphas={}
        for s in ss: P[s],alphas[s],_=reg.fit(raw[s])
        P=m.crop(P); del reg
    Y=m.crop({s:raw[s] for s in ss}); del raw
    A={r:x[:len(Y[ss[0]][r])] for r,x in A_full.items()}; del A_full
    base=m.CV(A); pr=m.make_projector(base); rr=sorted(A)
    q=[m.read(OLD/'P2/fwd'/f'{s}.json')['ZA']['real'] for s in ss0[:3]]
    alpha0=float(np.median([x for v in q for x in v['alpha_m0'].values()])); alpha1=float(np.median([x for v in q for x in v['alpha_m1'].values()]))
    ix=m.rng(31).integers(0,len(ss),(5000,len(ss)))
    dest=OUT/stage/variant/f'shard_{start:03d}_{stop:03d}'
    rhos=[0,.001,.003,.01,.03] if stage=='R1' else [0,.001,.003,.01]
    design={'stage':stage,'variant':variant,'start':start,'stop':stop,'subjects':ss,'calibration':ss0[:3],'seed':int(m.SEED),'alpha0':alpha0,'alpha1':alpha1,'rho':rhos,'tau_cal':taus_cal if stage=='R1' else None,'tau_fixed':[9,9],'floor_repeats':100,'legacy_floor_repeats':20,'donor':'original R1 segment_map, cropped EEG','reference':'leave-one-subject-out, shared references; conditional inference','metric':['channel_mean_delta','delta_r2'],'code_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT/'code').glob('*.py')}}
    design=json.loads(json.dumps(design,default=json_default)); dp=dest/'design.json'
    if dp.exists(): assert read(dp)==design,'Design mismatch'
    else: write(dp,design)
    for rep in range(start,stop):
        path=dest/f'repeat_{rep:03d}.json'
        if path.exists():
            saved=read(path); assert saved['repeat']==rep and saved['design_hash']==hashlib.sha256(dp.read_bytes()).hexdigest(); continue
        gen=m.rng(32,rep); Q=gen.normal(size=(4,128)); J={}; latent={}; proj={}
        for r in rr:
            n=len(A[r]); V=np.repeat(gen.normal(size=((n+299)//300,4)),300,axis=0)[:n]; Z,_=m.project(base,pr,r,V); Z/=Z.std(0,unbiased=False).clamp_min(1e-10); xc=base.X[r]-base.X[r].mean(0); rel=float((xc.T@Z).norm()/(xc.norm()*Z.norm())); assert rel<1e-5; proj[str(r)]=rel
            latent[r]=Z.float().cpu().numpy(); J[r]=(Z@torch.as_tensor(Q,device=m.DEV)).float().cpu().numpy()
        maps={s:m.segment_map(Y[s],gen) for s in ss} if stage=='R1' else {}; D={s:m.apply_map(Y[s],maps[s]) for s in ss} if maps else Y
        v={s:m.varmean(D[s]) for s in ss}; js={s:J for s in ss}; mix={}
        if variant=='heterogeneous':
            for i,s in enumerate(ss):
                E=m.rng(72,rep,i).normal(size=Q.shape); W=(Q+E)/np.sqrt(2); mix[s]=W.tolist(); js[s]={r:(latent[r]@W).astype('f') for r in rr}
        jvar={s:m.varmean(js[s]) for s in ss}; assert min(jvar.values())>0
        rows=[]; diagnostics={}; null_store={}; legacy_checks=[]
        def bits(V,taus): return m.score(m.emb(m.subtract(V,P)),refs,C,taus)['subject_bits']
        def arr(d): return np.array([d[s] for s in ss],float)
        def emit(rho,method,vals,**kw):
            vals=np.asarray(vals,float); assert np.isfinite(vals).all()
            rows.append(dict(rho=rho,method=method,subject_scores=dict(zip(ss,vals.tolist())),detected_subject_boot=bool(m.decision(vals.tolist(),ix)['detected']),**kw))
        if stage=='R1':
            # Same original-Y donor realizations for all doses and tau variants.
            newnull={k:[] for k in ('cal','fixed')}
            for k in range(100):
                sh={s:m.apply_map(Y[s],m.segment_map(Y[s],m.rng(33,rep,k,i))) for i,s in enumerate(ss)}
                for label,tau in [('cal',taus_cal),('fixed',[9,9])]: newnull[label].append(arr(bits(sh,tau)))
            newnull={k:np.asarray(x) for k,x in newnull.items()}
            legacy_maps=[{s:m.segment_map(D[s],m.rng(33,rep,k,i)) for i,s in enumerate(ss)} for k in range(20)] if rep<50 else []
        for rho in (rhos if stage!='R1' or rep<50 else [0]):
            scale={s:np.sqrt(rho/(1-rho)*v[s]/jvar[s]) for s in ss}
            sim=D if rho==0 else {s:{r:(D[s][r]+scale[s]*js[s][r]).astype('f') for r in rr} for s in ss}
            diagnostics[str(rho)]={}
            for s in ss:
                inj={r:sim[s][r]-D[s][r] for r in rr}; vi=float(m.varmean(inj)); vs=float(m.varmean(sim[s])); vy=float(v[s]); assert vs>0
                diagnostics[str(rho)][s]={'background_var':vy,'injected_var':vi,'combined_var':vs,'cross_covariance':(vs-vy-vi)/2,'realized_ratio':vi/vs,'component_ratio':vi/(vy+vi)}
                assert abs(vi/(vy+vi)-rho)<max(1e-6,rho*0.005)
            if stage=='R1':
                for label,tau in [('cal',taus_cal),('fixed',[9,9])]:
                    av=arr(bits(sim,tau)); null=newnull[label]; corrected=av-null.mean(0); p=float((1+np.count_nonzero(null.mean(1)>=av.mean()))/101)
                    emit(rho,'raw_subtract_'+label,av); emit(rho,'floor_'+label,corrected,p_mc=p,detected_mc=p<=.05)
                    if rep<50:
                        emit(rho,'original_floor20_'+label,av-null[:20].mean(0))
                if rep<50:
                    evaltau=np.asarray(m.score(m.emb(sim),refs,C)['tau_indices']).tolist()
                    for label,tau in [('eval',evaltau),('cal',taus_cal)]:
                        av=arr(bits(sim,tau));
                        if label=='eval': emit(rho,'legacy_subtract_eval',av)
                        legacy=np.asarray([arr(bits({s:m.apply_map(sim[s],mm[s]) for s in ss},tau)) for mm in legacy_maps]); emit(rho,'legacy_floor20_'+label,av-legacy.mean(0)); null_store[f'{rho}_{label}_legacy']=legacy.tolist()
                    null_store[f'{rho}_eval_tau']=evaltau
            # Fit each nested model once per dose, independent of retrieval tau.
            total={r:sum(sim[s][r] for s in ss) for r in A}; vals={k:{metric:[] for metric in ('channel_mean_delta','delta_r2')} for k in ('ZA','ZA_perp')}
            for s in ss:
                Z={r:m.z((total[r]-sim[s][r])/(len(ss)-1)) for r in A}; p0,_,_=base.fit(sim[s],alpha0,'all')
                for kind in ('ZA','ZA_perp'):
                    W=Z if kind=='ZA' else {r:m.project(base,pr,r,Z[r])[0].float().cpu().numpy() for r in A}
                    plus=m.CV({r:np.column_stack([A[r],W[r]]) for r in A}); p1,_,_=plus.fit(sim[s],alpha1,'all'); met=m.metrics(sim[s],p0,p1)
                    for metric in vals[kind]: vals[kind][metric].append(float(met[metric]))
                    del plus,p1; m.gc.collect(); torch.cuda.empty_cache()
                del p0
            for kind in vals:
                for metric,values in vals[kind].items(): emit(rho,kind+'_'+metric,values)
            print(stage,variant,rep,rho,flush=True)
        if stage=='R1' and rep<50:
            oldfiles=list((PREV/'R1/shuffled').glob(f'shard_*/repeat_{rep:02d}.json'))
            assert len(oldfiles)==1,('Missing or ambiguous original R1 repeat',rep,oldfiles)
            oldrows=read(oldfiles[0])['rows']
            for new,old in [('legacy_floor20_eval','floor_corrected'),('legacy_subtract_eval','subtraction_retrieval'),('ZA_channel_mean_delta','nested_TRF_raw_template'),('ZA_perp_channel_mean_delta','nested_TRF_orthogonal_template')]:
                for rho in rhos:
                    x=next(r for r in rows if r['method']==new and r['rho']==rho); y=next(r for r in oldrows if r['method']==old and r['rho']==rho)
                    assert set(x['subject_scores'])==set(y['subject_scores'])==set(ss)
                    a=arr(x['subject_scores']); b=arr(y['subject_scores']); err=float(np.max(np.abs(a-b)))
                    legacy_checks.append({'method':new,'rho':rho,'max_abs_error':err,'allclose':bool(np.allclose(a,b,rtol=1e-4,atol=1e-6)),'detection_match':bool(x['detected_subject_boot']==y['detected'])})
            # Preserve even unfavorable reproducibility results. Do not silently pool them.
        write(path,{'legacy_checks':legacy_checks,'repeat':rep,'design_hash':hashlib.sha256(dp.read_bytes()).hexdigest(),'rows':rows,'projection':proj,'spatial_weights':Q.tolist(),'subject_mixing':mix,'donor_maps':maps,'diagnostics':diagnostics,'null_scores':{k:x.tolist() for k,x in newnull.items()} if stage=='R1' else None,'legacy_null_scores':null_store})

def aggregate():
    from scipy.stats import binomtest
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    failures=[]
    for stage,variant,nrep in [('R1','shared',300),('R7','shared',30),('R7','heterogeneous',30)]:
        root=OUT/stage/variant
        try:
            ds=sorted([read(p) for p in root.glob('shard_*/repeat_*.json')],key=lambda d:d['repeat']); assert [d['repeat'] for d in ds]==list(range(nrep))
            rows=[]; keys=sorted({(r['method'],r['rho']) for d in ds for r in d['rows']})
            for method,rho in keys:
                pairs=[(d,r) for d in ds for r in d['rows'] if r['method']==method and r['rho']==rho]; n=len(pairs)
                expected=50 if stage=='R1' and (rho>0 or 'floor20' in method or method=='legacy_subtract_eval') else nrep; assert n==expected,(method,rho,n,expected)
                if stage=='R1':
                    for rule in ('detected_subject_boot','detected_mc'):
                        if rule not in pairs[0][1]: continue
                        k=sum(r[rule] for _,r in pairs); ci=binomtest(k,n).proportion_ci(method='wilson'); rows.append(dict(method=method,rho=rho,rule=rule,n=n,k=k,rate=k/n,ci_low=float(ci.low),ci_high=float(ci.high)))
                else:
                    if rho==0: continue
                    gains=[]; ids=sorted(pairs[0][1]['subject_scores'])
                    for d,r in pairs:
                        z=next(x for x in d['rows'] if x['method']==method and x['rho']==0); assert sorted(r['subject_scores'])==ids==sorted(z['subject_scores']); gains.append([r['subject_scores'][s]-z['subject_scores'][s] for s in ids])
                    a=np.array(gains); means=a.mean(1); rng=np.random.default_rng(20261213); ix=rng.integers(0,n,(5000,n)); lo,hi=np.quantile(means[ix].mean(1),[.025,.975]); rows.append(dict(method=method,rho=rho,n=n,gain=float(means.mean()),ci_low=float(lo),ci_high=float(hi),inference='injection-seed conditional on fixed EEG cohort'))
            if stage=='R1':
                checks=[x for d in ds[:50] for x in d['legacy_checks']]; assert len(checks)==50*5*4
                write(root/'legacy_reproduction.json',{'checks':len(checks),'all_numeric_match':all(x['allclose'] for x in checks),'all_decision_match':all(x['detection_match'] for x in checks),'max_abs_error':max(x['max_abs_error'] for x in checks),'mismatches':[x for x in checks if not(x['allclose'] and x['detection_match'])]})
                # Pair all ablation comparisons on exactly the first 50 realizations.
                ab=[]
                for rho in (0,.001,.003,.01,.03):
                    for left,right,lr,rrule in [('legacy_floor20_eval','legacy_floor20_cal','detected_subject_boot','detected_subject_boot'),('legacy_floor20_cal','original_floor20_cal','detected_subject_boot','detected_subject_boot'),('original_floor20_cal','floor_cal','detected_subject_boot','detected_subject_boot'),('floor_cal','floor_cal','detected_subject_boot','detected_mc')]:
                        pairs=[]
                        for d in ds[:50]:
                            x=next(r for r in d['rows'] if r['method']==left and r['rho']==rho); y=next(r for r in d['rows'] if r['method']==right and r['rho']==rho); pairs.append((int(x[lr]),int(y[rrule])))
                        ab.append({'rho':rho,'left':left,'right':right,'left_rule':lr,'right_rule':rrule,'n':50,'left_only':sum(a==1 and b==0 for a,b in pairs),'right_only':sum(a==0 and b==1 for a,b in pairs),'rate_difference':float(np.mean([b-a for a,b in pairs]))})
                write(root/'paired_ablation.json',ab)
            write(root/'summary.json',rows)
            with (root/'results.csv').open('w') as f: w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
            fig,ax=plt.subplots(figsize=(9,5)); groups=sorted({(r['method'],r.get('rule','')) for r in rows})
            for method,rule in groups:
                if stage=='R1' and ('floor20' in method or ('delta_r2' in method and 'channel_mean' not in method) or (method.startswith('floor_') and rule!='detected_mc')): continue
                q=sorted([r for r in rows if r['method']==method and r.get('rule','')==rule],key=lambda r:r['rho']); ax.plot([100*r['rho'] for r in q],[r['rate'] if stage=='R1' else r['gain'] for r in q],marker='o',label=method)
            ax.set(xlabel='Nominal injection (%)',ylabel='Conditional detection rate' if stage=='R1' else 'Paired gain'); ax.axhline(.05 if stage=='R1' else 0,ls='--',color='gray'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(root/'figure.png',dpi=180); fig.savefig(root/'figure.pdf'); plt.close(fig)
        except Exception as e: failures.append(f'{stage}/{variant}: {e!r}')
    try:
        roots=[OUT/'R7'/v for v in ('shared','heterogeneous')]; ds=[sorted([read(p) for p in root.glob('shard_*/repeat_*.json')],key=lambda d:d['repeat']) for root in roots]; assert all([d['repeat'] for d in x]==list(range(30)) for x in ds)
        contrasts=[]; ix=np.random.default_rng(20261213).integers(0,30,(5000,30))
        for method in ('ZA_channel_mean_delta','ZA_delta_r2','ZA_perp_channel_mean_delta','ZA_perp_delta_r2'):
            for rho in (.001,.003,.01):
                def gain(d):
                    a=next(r for r in d['rows'] if r['method']==method and r['rho']==rho)['subject_scores']; b=next(r for r in d['rows'] if r['method']==method and r['rho']==0)['subject_scores']; assert set(a)==set(b); return np.mean([a[s]-b[s] for s in a])
                x=np.array([gain(b)-gain(a) for a,b in zip(*ds)]); contrasts.append({'method':method,'rho':rho,'heterogeneous_minus_shared_gain':float(x.mean()),'ci95_conditional':np.quantile(x[ix].mean(1),[.025,.975]).tolist(),'n_seeds':30})
        write(OUT/'R7/paired_mixing_contrasts.json',contrasts)
    except Exception as e: failures.append(f'R7 contrasts: {e!r}')
    write(OUT/'aggregation_status.json',{'failures':failures}); assert not failures,failures

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['R1','R7','ratio','aggregate']); p.add_argument('--start',type=int,default=0); p.add_argument('--stop',type=int,default=0); p.add_argument('--variant',choices=['shared','heterogeneous'],default='shared'); a=p.parse_args()
    if a.stage=='ratio': ratio()
    elif a.stage=='aggregate': aggregate()
    else: experiment(a.stage,a.start,a.stop,a.variant)
