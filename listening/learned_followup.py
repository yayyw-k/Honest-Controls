"""R4/R8 extension of exact saved matched_real_eeg_audit source. Server preflight required."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1])); import paths as _paths
import argparse, hashlib, json, types, sys, os
from pathlib import Path
import numpy as np
import torch
H=_paths.WORK; O=H/'followup'

def load_source():
    p=_paths.code('matched_real_eeg_audit.py')
    src=p.read_text(); expected=Path(__file__).with_name('matched_source.sha256').read_text().strip()
    if hashlib.sha256(p.read_bytes()).hexdigest()!=expected: raise RuntimeError('Original matched source differs from reviewed snapshot')
    # Only change manifest selection; preserve architecture, optimizer, normalization and donor code.
    old="man=json.loads((root/'results/split_manifest.json').read_text()); rows="
    assert src.count(old)==1
    src=src.replace(old,"man=json.loads(Path(a.manifest_override).read_text()); rows=")
    checkpoint_hook="m.load_state_dict(state); test=evaluate('test',True);"
    assert src.count(checkpoint_hook)==1
    src=src.replace(checkpoint_hook,"m.load_state_dict(state); torch.save(state,out/f'{seed}_{c}_best_state.pt'); test=evaluate('test',True);")

    m=types.ModuleType('matched_reviewed'); m.__file__=str(p); exec(compile(src,str(p),'exec'),m.__dict__); return m

def atomic(p,d):
    p=Path(p); t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2,allow_nan=False)); t.replace(p)

def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['R4','R8']); p.add_argument('--fold',type=int,default=0); p.add_argument('--background',choices=['real','shuffled'],default='real'); p.add_argument('--rho',type=float,default=0); p.add_argument('--key',choices=['random','semantic'],default='random'); p.add_argument('--seed',type=int,required=True); a=p.parse_args()
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    m=load_source(); base=H/'reading/results/matched_audio_full_v1'; ref=json.loads((base/'settings.json').read_text()); cfg=argparse.Namespace(**ref['args']); assert cfg.domain=='audio'; assert cfg.primary_k==12 and {12,32}<=set(cfg.candidates)
    # Use actual prior settings, not guessed seed/epoch defaults.
    assert a.seed in cfg.seeds,(a.seed,cfg.seeds); cfg.seeds=[a.seed]; cfg.candidates=[12,32]
    root=Path(cfg.audio_root); mp=root/'results/split_manifest.json'; man=json.loads(mp.read_text()); orig=json.loads(mp.read_text())
    for s in m.SPLITS:
        assert set(man[s]['subjects'])==set(ref['split'][s]['subjects']); assert set(man[s]['runs'])==set(ref['split'][s]['groups'])
    assert len(man['test']['subjects'])==3
    if a.stage=='R4':
        assert a.fold in (1,2) and a.rho==0 and a.background=='real'
        train=sorted(man['train']['subjects']); assert len(train)>=6
        # Prefer requested example folds only if all six are originally training subjects; otherwise deterministic disjoint train triples.
        suggested=[['sub-04','sub-09','sub-13'],['sub-05','sub-11','sub-17']]
        folds=suggested if set(sum(suggested,[]))<=set(train) else [train[:3],train[3:6]]
        new=folds[a.fold-1]; man['train']['subjects']=sorted((set(train)-set(new))|set(orig['test']['subjects'])); man['test']['subjects']=new
    else: assert a.fold==0 and a.rho in (0,.003,.01)
    tag=f'fold{a.fold}_seed{a.seed}' if a.stage=='R4' else f'{a.background}_{a.key}_rho{a.rho:g}_seed{a.seed}'
    out=O/('R4_extended' if a.stage=='R4' else 'R8')/tag; out.mkdir(parents=True,exist_ok=True)
    if (out/'COMPLETE').exists(): return
    # A failed run is never mistaken for complete; overwrite partial files only in identical design.
    design={'stage':a.stage,'args':vars(a),'original_settings':ref['args'],'split':man,'source_hash':Path(__file__).with_name('matched_source.sha256').read_text().strip(),'wrapper_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'injection':'recording-wise nominal component fraction; centered acoustic design orthogonality; random or train-only target PCA; original within-run roll donor'}
    dp=out/'design.json'; assert not dp.exists() or json.loads(dp.read_text())==design,'design changed'; atomic(dp,design)
    atomic(out/'split_manifest.json',man); cfg.manifest_override=str(out/'split_manifest.json'); cfg.out=str(out)
    factory,meta=m.audio_factory(cfg); diagnostics={}; latents={}; Q=np.random.default_rng(m.stable('R8-spatial',a.seed)).normal(size=(4,128))
    # Fit semantic key solely on train-run valid target vectors. Random key is original requested mechanism.
    if a.stage=='R8' and a.rho>0 and a.key=='semantic':
        from sklearn.decomposition import PCA
        def text(r):
            with np.load(root/f'embeddings/run-{r:02d}.npz') as d: return d['text'].astype(float),d['text_valid'].astype(bool)
        train=np.concatenate([x[v] for x,v in (text(r) for r in man['train']['runs'])]); pca=PCA(n_components=4,svd_solver='full').fit(train); np.savez(out/'semantic_pca.npz',mean=pca.mean_,components=pca.components_)
    def get_latent(r,D):
        if r in latents:return latents[r]
        n=len(D)//300; rng=np.random.default_rng(m.stable('R8-latent',a.seed,r)); V=rng.normal(size=(n,4))
        if a.key=='semantic':
            x,valid=text(int(r)); assert len(x)==n; V=np.zeros((n,4)); V[valid]=pca.transform(x[valid])
        V=np.repeat(V,300,axis=0); dev='cuda:0'; X=torch.as_tensor(D,dtype=torch.float64,device=dev); X-=X.mean(0); Z=torch.as_tensor(V,dtype=torch.float64,device=dev); Z-=Z.mean(0); G=X.T@X; l,U=torch.linalg.eigh(G); keep=l>max(float(l.max())*1e-10,1e-10); Z-=X@(U[:,keep]@((U[:,keep].T@(X.T@Z))/l[keep,None])); Z/=Z.std(0,unbiased=False).clamp_min(1e-10); rel=float((X.T@Z).norm()/(X.norm()*Z.norm())); assert rel<1e-5; latents[r]=Z.float().cpu().numpy(); diagnostics[f'projection_{r}']=rel; return latents[r]
    def var(x):return float(np.var(x.astype(np.float64),axis=0).mean())
    def wrap(split):
        for row in factory(split):
            if a.stage=='R4' or (a.background=='real' and a.rho==0):yield row;continue
            y=row['y']; n=len(y)//300; shift=row['donor']; bg=y
            if a.background=='shuffled':
                # Null: two distinct nonidentity rolls of original data. Never let the second undo the first.
                assert n>=3,(row['group'],n)
                rng=np.random.default_rng(m.stable('R8-null',cfg.null_seed,split,row['sub'],row['group'])); first=int(rng.integers(1,n)); choices=[i for i in range(1,n) if (first+i)%n!=0]; shift=int(rng.choice(choices)); bg=np.roll(y.reshape(n,300,128),first,axis=0).reshape(y.shape)
            sim=bg
            if a.rho:
                J=(get_latent(row['group'],row['D'])@Q).astype('float32'); v=var(bg); j=var(J); assert j>0 and v>0; sim=(bg+np.sqrt(a.rho/(1-a.rho)*v/j)*J).astype('float32'); vi=var(sim-bg); assert abs(vi/(v+vi)-a.rho)<max(1e-6,.005*a.rho); diagnostics[f'{split}/{row["sub"]}/{row["group"]}']={'component':vi/(v+vi),'realized':vi/var(sim),'covariance':(var(sim)-v-vi)/2}
            z=np.roll(sim.reshape(n,300,128),shift,axis=0).reshape(y.shape)
            yield dict(row,y=sim,z=z,donor=shift)
    data,info=m.preprocess(cfg,wrap,meta); atomic(out/'settings.json',{'args':vars(cfg),'split':meta,'preprocess':info}); atomic(out/'injection_diagnostics.json',diagnostics); m.train(cfg,data,out,torch.device('cuda:0'))
    # Compare exact zero real condition with saved original query scores; do not suppress mismatch.
    if a.stage=='R8' and a.background=='real' and a.rho==0:
        checks=[]
        for c in m.CONDS:
            for k in cfg.candidates:
                name=f'{a.seed}_{c}_K{k}.npz'
                with np.load(base/name,allow_pickle=False) as x,np.load(out/name,allow_pickle=False) as y:
                    same=all(np.array_equal(x[v],y[v]) for v in ('subject','group','label')); checks.append({'file':name,'query_match':same,'top1_match':bool(same and np.allclose(x['top1'],y['top1'],atol=1e-6))})
        atomic(out/'legacy_reproduction.json',checks)
    atomic(out/'checkpoint_hashes.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*_best_state.pt')})
    (out/'COMPLETE').write_text('completed; check aggregate and legacy comparison\n')
if __name__=='__main__':main()
