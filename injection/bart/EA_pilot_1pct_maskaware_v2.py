import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import ast, csv, fcntl, hashlib, json, os, pickle, subprocess, sys
from collections import Counter, defaultdict, deque
from pathlib import Path
import numpy as np

H=_paths.WORK; V5=H/'followup'; ROOT=H/'bart_adapter'
SRC=_paths.code('train_bart_final.py'); RAW=H/'reading/features'
OUT=V5/'EA_pilot_1214'; PRE=OUT/'injection_design_seed42_maskaware_v2'; CTRL=H/'stage'
SEED=42; RHO=.01; PHASES=('train','val','test'); DIMS=2520

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def write(p,d):
    p=Path(p); t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2,allow_nan=False)); t.replace(p)

def word(s): return str(s).lower().strip()

def legacy_gate():
    assert sha(SRC)==json.loads((_paths.HASHES).read_text())['bart']['sha256']
    for m in ('eeg','shuffle'):
        d=OUT/f'rho0_{m}_seed42'; a=json.loads((d/'legacy_check.json').read_text())
        assert (d/'COMPLETE').is_file() and a['source_sha256']==sha(SRC)
        assert a['byte_identical'] and a['prediction_agreement']==1 and a['queries']==602 and a['candidates']==51
        assert sha(d/'predictions.csv')==sha(ROOT/'results/final'/f'{m}_seed42/predictions.csv')

def load_data():
    data={p:pickle.load((ROOT/'data_v2'/f'{p}.pkl').open('rb')) for p in PHASES}
    assert [len(data[p]) for p in PHASES]==[3284,706,709]
    texts={p:{' '.join(r['text'].casefold().split()) for r in data[p]} for p in PHASES}
    assert not (texts['train']&texts['val'] or texts['train']&texts['test'] or texts['val']&texts['test'])
    rng=np.random.default_rng(SEED); donors={}
    for p in PHASES:
        groups=defaultdict(list); rows=data[p]
        for i,r in enumerate(rows): groups[(r['subject'],r['length'])].append(i)
        ids=[]; mapping={}
        for i,r in enumerate(rows):
            cand=[j for j in groups[(r['subject'],r['length'])] if rows[j]['text']!=r['text']]
            if cand: ids.append(i); mapping[i]=int(rng.choice(cand))
        donors[p]=(ids,mapping)
    assert [len(donors[p][0]) for p in PHASES]==[3213,574,602]
    assert len({data['test'][i]['text'] for i in donors['test'][0]})==51
    return data,donors

def verify_slots(data):
    pending=defaultdict(deque); n=0; fields=Counter()
    for p,rows in data.items():
        for i,r in enumerate(rows): pending[(r['subject'],r['text'])].append((p,i))
    for path in sorted(RAW.glob('SR_*.pkl')):
        subject=path.stem.removeprefix('SR_')
        with path.open('rb') as f: sentences=pickle.load(f)
        for sent in sentences:
            if not isinstance(sent,dict): continue
            k=(subject,sent.get('text')); words=sent.get('words')
            if k not in pending or not words: continue
            assert pending[k], ('extra raw record',k)
            p,i=pending[k].popleft(); r=data[p][i]; tokens=r['text'].split()
            assert len(words)==len(tokens)==r['length']
            # Verify a real lexical field across every source word, not just slot counts.
            candidates=[key for key in words[0] if all(isinstance(w.get(key),str) and word(w[key])==word(t) for w,t in zip(words,tokens))]
            assert candidates, ('word field/order mismatch',subject,r['text'],list(words[0]))
            fields[candidates[0]]+=1
            for j,w in enumerate(words):
                e=np.asarray(w['eeg'],dtype=np.float32)
                if e.shape==() and np.isnan(e): e=np.full((3,8,105),np.nan,np.float32)
                assert e.shape==(3,8,105)
                e=e.reshape(-1).copy(); e[~np.isfinite(e)]=np.nan
                assert np.array_equal(e,r['eeg'][j],equal_nan=True), (subject,i,j)
            assert np.array_equal(np.isfinite(r['eeg']).any(1),r['observed'])
            n+=1
        del sentences
    assert n==4699 and not any(pending.values()), n
    return {'rows':n,'word_fields':dict(fields),'exact_raw_eeg_slot_agreement':True}

def exact_normalizer(data):
    tree=ast.parse(SRC.read_text()); nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('fit_stats','normalize')]
    assert len(nodes)==2
    ns={'np':np,'data':data}; exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SRC),'exec'),ns)
    mu,sd=ns['fit_stats']('eeg',DIMS)
    return mu,sd,ns['normalize']

def fit_mask_correction(rows, keys, design, ids, Q):
    # Fit nuisance correction only on training rows, separately for
    # groups of EEG features sharing the same finite-value mask.
    D=np.concatenate([design[i] for i in ids]); R=np.concatenate([keys[i] for i in ids])
    finite=np.concatenate([np.isfinite(rows[i]['eeg']) for i in ids])
    active=D[:,0]!=0
    finite &= active[:,None]
    packed=np.packbits(finite,axis=0).T.copy()
    _, inv=np.unique(packed,axis=0,return_inverse=True)
    inv=inv.reshape(-1)
    W=np.zeros((D.shape[1],Q.shape[1]),np.float64)
    disabled=[]; counts=[]
    for g in np.unique(inv):
        cols=np.flatnonzero(inv==g); ok=finite[:,cols[0]]
        counts.append(int(ok.sum()))
        if not ok.any():
            Q[:,cols]=0; disabled.extend(cols.tolist()); continue
        correction=np.linalg.lstsq(D[ok],R[ok],rcond=1e-10)[0]
        W[:,cols]=correction@Q[:,cols]
    return W, {'mask_groups':len(counts),'group_train_counts':counts,'disabled_features':disabled}

def component(row,key,D,Q,W):
    return (key@Q-D@W)*np.isfinite(row['eeg'])

def moments(rows,keys,ids,Q,mu,sd,normalize,amp=None,design=None,W=None):
    sx=np.zeros(DIMS); sj=sx.copy(); xx=sx.copy(); jj=sx.copy(); xj=sx.copy(); n=0
    cross=np.zeros((13,DIMS)); dn=0.; jn=0.
    for i in ids:
        r=rows[i]; x=normalize(r['eeg'],mu,sd).astype(np.float64)
        j=component(r,keys[i],design[i],Q,W)
        if amp is not None: j=(x+amp*j).astype(np.float32).astype(np.float64)-x
        sx+=x.sum(0); sj+=j.sum(0); xx+=(x*x).sum(0); jj+=(j*j).sum(0); xj+=(x*j).sum(0); n+=len(x)
        if design is not None:
            d=design[i]; cross+=d.T@j; dn+=float((d*d).sum()); jn+=float((j*j).sum())
    vx=float(np.mean(xx/n-(sx/n)**2)); vj=float(np.mean(jj/n-(sj/n)**2)); cov=float(np.mean(xj/n-sx*sj/n**2))
    assert vx>0 and vj>0
    return {'slots':n,'base_variance':vx,'component_variance':vj,'covariance':cov,'component_ratio':vj/(vx+vj),'combined_variance_ratio':vj/(vx+vj+2*cov),'nuisance_cross_norm':float(np.linalg.norm(cross)/max(np.sqrt(dn*jn),1e-20)) if design is not None else None}

def prepare():
    from sentence_transformers import SentenceTransformer
    from sklearn.decomposition import PCA
    legacy_gate(); assert not PRE.exists(), PRE
    data,donors=load_data(); alignment=verify_slots(data); print('SLOT ALIGNMENT PASS',alignment,flush=True)
    mu,sd,normalize=exact_normalizer(data)
    freq=Counter(word(t) for i in donors['train'][0] for t,o in zip(data['train'][i]['text'].split(),data['train'][i]['observed']) if o)
    vocab=sorted(freq); ix={w:i for i,w in enumerate(vocab)}
    enc=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu',local_files_only=True)
    emb=enc.encode(vocab,batch_size=128,show_progress_bar=False); pca=PCA(n_components=4,svd_solver='full'); Z=pca.fit_transform(emb).astype(np.float64); del enc,emb
    def make(r):
        tokens=[word(t) for t in r['text'].split()]; n=len(tokens)
        base=np.column_stack([list(map(len,tokens)),np.log1p([freq[t] for t in tokens]),np.arange(n)])
        D=np.ones((n,13)); pos=np.arange(n)
        for k,lag in enumerate((-1,0,1)):
            j=pos+lag; valid=(j>=0)&(j<n); block=np.zeros((n,4)); block[valid,:3]=base[j[valid]]; block[valid,3]=1; D[:,1+4*k:5+4*k]=block
        ok=np.array([t in ix for t in tokens])&np.asarray(r['observed'],bool)
        V=np.zeros((n,4)); V[ok]=Z[[ix[t] for t,o in zip(tokens,ok) if o]]
        return D,V,ok
    parts={p:[make(r) for r in data[p]] for p in PHASES}
    train=donors['train'][0]; Dfit=np.concatenate([parts['train'][i][0][parts['train'][i][2]] for i in train]); Vfit=np.concatenate([parts['train'][i][1][parts['train'][i][2]] for i in train]); B=np.linalg.lstsq(Dfit,Vfit,rcond=1e-10)[0]; Rfit=Vfit-Dfit@B
    orth=float(np.linalg.norm(Dfit.T@Rfit)/max(np.linalg.norm(Dfit)*np.linalg.norm(Rfit),1e-20)); assert orth<1e-8,orth
    Q=np.random.default_rng(SEED+70000).normal(size=(4,DIMS)).astype(np.float32).astype(np.float64)
    keys={}; design={}; coverage={}
    for p in PHASES:
        keys[p]=[]; design[p]=[]
        for D,V,ok in parts[p]:
            R=np.zeros_like(V); R[ok]=V[ok]-D[ok]@B; keys[p].append(R); design[p].append(D*ok[:,None])
        coverage[p]={'known_observed_slots':int(sum(parts[p][i][2].sum() for i in donors[p][0])),'eligible_slots':int(sum(data[p][i]['length'] for i in donors[p][0]))}
    W,mask_report=fit_mask_correction(data['train'],keys['train'],design['train'],train,Q)
    a=moments(data['train'],keys['train'],train,Q,mu,sd,normalize,design=design['train'],W=W); amp=float(np.sqrt(RHO/(1-RHO)*a['base_variance']/a['component_variance']))
    diagnostics={}
    for p in PHASES:
        ids,mapping=donors[p]; sh=[mapping[i] for i in ids]; diagnostics[p]={}
        for mode,used in [('eeg',ids),('shuffle',sh)]:
            diagnostics[p][mode]=moments(data[p],keys[p],used,Q,mu,sd,normalize,amp,design[p],W)
        diagnostics[p]['same_word_fraction_after_shuffle']=float(np.mean([word(a)==word(b) for i,j in zip(ids,sh) for a,b in zip(data[p][i]['text'].split(),data[p][j]['text'].split())]))
    tr=diagnostics['train']['eeg']; assert abs(tr['component_ratio']-RHO)<=5e-5,tr
    assert tr['nuisance_cross_norm']<1e-6,tr
    PRE.mkdir(); arrays={'Q':Q,'W':W,'amp':np.array(amp),'B':B,'pca_components':pca.components_,'pca_mean':pca.mean_,'mu':mu,'sd':sd,'vocab_keys':Z}
    for p in PHASES:
        arrays[p+'_keys']=np.concatenate(keys[p]); arrays[p+'_design']=np.concatenate(design[p]); arrays[p+'_offsets']=np.r_[0,np.cumsum([len(k) for k in keys[p]])]; arrays[p+'_eligible']=np.array(donors[p][0]); arrays[p+'_donors']=np.array([donors[p][1][i] for i in donors[p][0]])
    np.savez_compressed(PRE/'keys.npz',**arrays)
    report={'rho':RHO,'seed':SEED,'alignment':alignment,'fit':'eligible observed train slots only; full train vocabulary, MiniLM PCA4, R6-style lag -1/0/+1 nuisance length/log frequency/position/presence; OOV and missing slots unchanged','orthogonality_latent_train':orth,'mask_aware_correction':mask_report,'previous_wrapper_sha256':'011199368474d07d9c4fce187cb0a204b33fb11457d30df8994aa075de1c560f','revision':'Train-only per-feature mask-group nuisance correction, preserving zero injection at OOV and missing features; original latent PCA, mixing seed, donor map and dose unchanged. Effective spatial pattern is mask-dependent.','coverage':coverage,'amplitude':amp,'diagnostics':diagnostics,'source_sha256':sha(SRC),'wrapper_sha256':sha(Path(__file__)),'data_sha256':{p:sha(ROOT/'data_v2'/f'{p}.pkl') for p in PHASES},'keys_sha256':sha(PRE/'keys.npz'),'vocabulary':vocab,'train_word_frequency':dict(freq),'note':'Synthetic oracle from reference words, not natural EEG. rho is injected-component variance / sum of component variances; covariance and fraction of combined variance reported separately. Train amplitude fixed for validation/test and shuffle.'}
    write(PRE/'design.json',report); print('INJECTION DESIGN PASS',json.dumps({k:v for k,v in report.items() if k not in ('vocabulary','train_word_frequency')}),flush=True)

def run(mode):
    legacy_gate(); d=json.loads((PRE/'design.json').read_text()); assert d['wrapper_sha256']==sha(Path(__file__)) and d['keys_sha256']==sha(PRE/'keys.npz')
    for p in PHASES: assert d['data_sha256'][p]==sha(ROOT/'data_v2'/f'{p}.pkl')
    z=dict(np.load(PRE/'keys.npz')); dest=OUT/f'rho0.01_{mode}_seed42'; assert not dest.exists(),dest
    def inject(eeg,row,phase,index):
        off=z[phase+'_offsets']; key=z[phase+'_keys'][off[index]:off[index+1]]; assert len(key)==len(eeg)
        D=z[phase+'_design'][off[index]:off[index+1]]
        return (eeg+float(z['amp'])*component(row,key,D,z['Q'],z['W'])).astype(np.float32)
    def gate(data,donors,em,es):
        assert np.array_equal(em,z['mu']) and np.array_equal(es,z['sd'])
        for p in PHASES:
            ids,m=donors[p]; assert np.array_equal(ids,z[p+'_eligible']) and np.array_equal([m[i] for i in ids],z[p+'_donors'])
    s=SRC.read_text()
    edits=[('class AuditDataset(Dataset):','gate(data, donors, em, es)\n\nclass AuditDataset(Dataset):'),('eeg = normalize(r["eeg"], em, es)','eeg = inject(normalize(r["eeg"], em, es), r, self.phase, i)'),('eeg = normalize(donor["eeg"], em, es)','eeg = inject(normalize(donor["eeg"], em, es), donor, self.phase, self.mapping[i])'),('out = ROOT / "results" / args.tag / f"{args.mode}_seed{args.seed}"',f'out = Path({str(dest)!r})')]
    for old,new in edits: assert s.count(old)==1,old; s=s.replace(old,new)
    sys.argv=[str(SRC),'--mode',mode,'--seed','42','--epochs','1','--batch-size','16','--lr','2e-5','--tag','EA_pilot']
    exec(compile(s,str(SRC),'exec'),{'__file__':str(SRC),'__name__':'__main__','inject':inject,'gate':gate})
    def read(p):
        with p.open() as f: return list(csv.DictReader(f))
    rows=read(dest/'predictions.csv'); old=read(OUT/f'rho0_{mode}_seed42/predictions.csv'); assert len(rows)==len(old)==602
    assert [(r['subject'],r['reference']) for r in rows]==[(r['subject'],r['reference']) for r in old]
    met=json.loads((dest/'metrics.json').read_text()); assert met['retrieval_candidates']==51 and not met['teacher_forcing_eval']
    write(dest/'pilot_report.json',{'rho':RHO,'mode':mode,'metrics':met,'unique_predictions':len({r['prediction'] for r in rows}),'design_sha256':sha(PRE/'design.json'),'keys_sha256':sha(PRE/'keys.npz'),'query_match':True})
    (dest/'COMPLETE').write_text('execution complete; scientific review pending\n')

def controller():
    legacy_gate(); lock=(H/'.acl_followup_gpu_3.lock').open('a+'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    info=subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip(); uuid,mem=[x.strip() for x in info.split(',')]; assert int(mem)<=200,info
    env={**os.environ,'CUDA_DEVICE_ORDER':'PCI_BUS_ID','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4'}
    if not PRE.exists(): subprocess.run([str(_paths.PYTHON),'-u',__file__,'prepare'],env={**env,'CUDA_VISIBLE_DEVICES':''},check=True)
    else: assert (PRE/'design.json').is_file(), 'Incomplete design; review before retry'
    for mode in ('eeg','shuffle'):
        dest=OUT/f'rho0.01_{mode}_seed42'; assert not dest.exists(),dest
        subprocess.run([sys.executable,'-u',__file__,mode],env={**env,'CUDA_VISIBLE_DEVICES':uuid},check=True)
    results={}
    for rho in ('0','0.01'):
        results[rho]={}
        for m in ('eeg','shuffle'):
            dest=OUT/f'rho{rho}_{m}_seed42'; assert (dest/'COMPLETE').is_file()
            met=json.loads((dest/'metrics.json').read_text()); rows=list(csv.DictReader((dest/'predictions.csv').open())); results[rho][m]={**met,'unique_predictions':len({r['prediction'] for r in rows})}
        results[rho]['eeg_minus_shuffle']={k:results[rho]['eeg'][k]-results[rho]['shuffle'][k] for k in ('bleu1','token_f1','retrieval_top1')}
    write(OUT/'pilot_summary.json',{'results':results,'scientific_validation':'PENDING','full_40_runs_started':False,'design':str(PRE/'design.json')})
    print('===== EA PILOT 4/4 COMPLETE; MANUAL REVIEW =====',flush=True)
    print(json.dumps(results,indent=2),flush=True)

if __name__=='__main__':
    if len(sys.argv)==1: controller()
    elif sys.argv[1]=='prepare': prepare()
    else: assert sys.argv[1] in ('eeg','shuffle'); run(sys.argv[1])
