#!/usr/bin/env python3
"""Matched real-EEG audit: shared TRAIN-only ridge and paired donor controls.
New harmonized protocol, not an exact reproduction of prior scores.
Run from reading; requires original frp_deconv.py.
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1])); import paths as _paths
import argparse, json, random, pickle, hashlib, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly
from scipy.linalg import solve
import torch
from torch import nn
from torch.nn import functional as F

SPLITS=('train','val','test')
CONDS=('raw','shuffled','subtract','refit','prediction_only','actual_residual')
def save(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False))
def stable(*s):
    return int.from_bytes(hashlib.sha256(repr(s).encode()).digest()[:8],'little')
def norm(s): return ' '.join(str(s).casefold().split())
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def audio_factory(a):
    root=Path(a.audio_root); man=json.loads((root/'results/split_manifest.json').read_text()); rows={v['run']:v for v in man['alignment']}
    ac={}; targets={}; valid={}
    for r,row in rows.items():
        n=row['segments_3s']
        with np.load(root/f'data/bro_feat_fwd/stim_run-{r:02d}.npz') as d: env=d['env']; onset=d['onset']
        with np.load(root/f'data/bro_feat_mel/fwd_run-{r:02d}.npz') as d: A=d['X']
        assert A.shape[1]==37 and len(A)==len(env)
        ac[r]=np.column_stack([env,onset,A[:,:17],A[:,18:]])[:n*300].astype('float32')
        with np.load(root/f'embeddings/run-{r:02d}.npz') as d: targets[r]=d['text'].astype('float32'); valid[r]=d['text_valid'].astype(bool)
        assert targets[r].shape==(n,384) and len(ac[r])==n*300
    x=np.concatenate([ac[r] for r in man['train']['runs']]); mu=x.mean(0); sd=x.std(0)+1e-8; del x
    def recordings(split):
        for sub in man[split]['subjects']:
            for r in man[split]['runs']:
                row=rows[r]; n=row['segments_3s']; T=n*300
                if n<2: continue
                with np.load(root/f'data/bro_feat_fwd/{sub}_run-{r:02d}.npz') as d: y=d['eeg'].T.astype('float32')
                if len(y)<T or len(y)/(row['audio_seconds']*100)>1.10: continue
                y=y[:T]; assert y.shape==(T,128) and np.isfinite(y).all()
                s=(ac[r]-mu)/sd; D=np.zeros((T,38*51),np.float32)
                for lag in range(51): D[lag:,lag*38:(lag+1)*38]=s[:T-lag]
                rng=np.random.default_rng(stable(a.null_seed,split,sub,r)); shift=int(rng.integers(1,n)); z=np.roll(y.reshape(n,300,128),shift,axis=0).reshape(T,128)
                ix=np.flatnonzero(valid[r]);
                def epochs(v,coef=None): return v.reshape(n,300,128)[ix].transpose(0,2,1).copy()
                yield dict(sub=sub,group=str(r),D=D,y=y,z=z,epoch=epochs,labels=[f'{r}:{i}' for i in ix],target=targets[r][ix],donor=shift)
    meta={s:{'subjects':man[s]['subjects'],'groups':man[s]['runs']} for s in SPLITS}
    return recordings,meta

def reading_factory(a):
    root=Path(a.read_root); sys.path.insert(0,str(_paths.code('frp_deconv.py').parent)); import frp_deconv as fd
    paths=sorted((root/'frp_matched').glob(f'{a.task}_*.npz')); assert len(paths)>=12
    subs=[p.stem.split('_',1)[1] for p in paths[:12]]
    tx={s:[m['text'] for m in pickle.load(open(root/'features'/f'{a.task}_{s}.pkl','rb'))] for s in subs}
    texts=sorted({norm(t) for ts in tx.values() for t in ts}); rng=np.random.default_rng(a.split_seed); rng.shuffle(subs); rng.shuffle(texts); n=len(texts)
    meta={s:{'subjects':ss,'groups':tt} for s,ss,tt in zip(SPLITS,[subs[:8],subs[8:10],subs[10:]],[texts[:int(.7*n)],texts[int(.7*n):int(.85*n)],texts[int(.85*n):]])}
    from sentence_transformers import SentenceTransformer
    embed=SentenceTransformer(a.minilm,device='cpu',local_files_only=not a.allow_download)
    cache={}
    def recordings(split):
        allowed=set(meta[split]['groups'])
        for sub in meta[split]['subjects']:
            raw=np.atleast_1d(fd.sio.loadmat(root/'data/zuco1'/a.task/f'results{sub}_{a.task}.mat',squeeze_me=True,struct_as_record=False)['sentenceData']); assert len(raw)==len(tx[sub])
            streams=[]
            for si,s in enumerate(raw):
                text=norm(tx[sub][si]);
                if text not in allowed: continue
                R=np.asarray(s.rawData,float)
                if R.ndim!=2 or R.shape[0]!=105 or R.shape[1]<max(100,fd.PRE+fd.POST) or not isinstance(s.word,np.ndarray) or not np.isfinite(R).all(): continue
                ev=fd.sentence_events(s,R)
                if ev is None: continue
                X=fd.design(R.shape[1],ev); P=fd.predictors(ev)
                if not np.isfinite(X.data).all(): continue
                R=sosfiltfilt(butter(4,[.5,15],btype='bandpass',fs=500,output='sos'),R,axis=1).T.astype('float32')
                rec=[]
                for wi,w in enumerate(np.atleast_1d(s.word)):
                    if fd.scal(w.nFixations)<=0: continue
                    fp=np.atleast_1d(np.asarray(w.fixPositions,float)).astype(int)-1
                    if not len(fp): continue
                    k=int(fp[0]);
                    if not 0<=k<len(ev['onset']) or not ev['measured'][k]: continue
                    t=int(ev['onset'][k]); word=norm(w.content)
                    if t-fd.PRE<0 or t+fd.POST>len(R) or not any(c.isalpha() for c in word): continue
                    rec.append((t,k,word))
                if rec: streams.append((text,R,X,ev,P,rec))
            del raw
            missing=sorted({w for _,_,_,_,_,rs in streams for _,_,w in rs}-set(cache))
            if missing:
                vec=embed.encode(missing,batch_size=128,normalize_embeddings=True,show_progress_bar=False); assert vec.shape==(len(missing),384); cache.update(zip(missing,vec))
            rng=np.random.default_rng(stable(a.null_seed,split,sub)); excluded=0
            for i,(text,y,D,ev,P,rec) in enumerate(streams):
                pool=[j for j,(t,r,*_) in enumerate(streams) if t!=text and len(r)>=len(y)]
                if not pool: excluded+=1; continue # no concatenation, no artificial joins
                j=int(rng.choice(pool)); donor=streams[j][1]; start=int(rng.integers(len(donor)-len(y)+1)); z=donor[start:start+len(y)]
                def epochs(v,coef=None):
                    out=[]
                    for t,k,w in rec:
                        lo=t-fd.PRE; hi=t+fd.POST; ep=v[lo:hi].copy()
                        if coef is not None:
                            tt,own=fd.event_pred(coef,ev,k,len(y),P); ok=(tt>=lo)&(tt<hi); ep[tt[ok]-lo]-=own[ok]
                        ep=ep-ep[:fd.PRE].mean(0); ep=ep[fd.PRE:]; out.append(resample_poly(ep,1,5,axis=0).T.astype('float32'))
                    return np.stack(out)
                yield dict(sub=sub,group=text,D=D,y=y,z=z,epoch=epochs,labels=[w for _,_,w in rec],target=np.stack([cache[w] for _,_,w in rec]),donor=hashlib.sha256(repr((streams[j][0],start)).encode()).hexdigest())
            print('READ',split,sub,'sentences',len(streams),'excluded_no_long_donor',excluded,flush=True)
    return recordings,meta

def preprocess(a, factory, meta):
    for i,s in enumerate(SPLITS):
        for t in SPLITS[i+1:]:
            for k in ('subjects','groups'): assert not set(meta[s][k])&set(meta[t][k]),(s,t,k)
    G=H=J=None; n=0
    for r in factory('train'):
        D=r['D'].astype('float64'); y=r['y'].astype('float64'); z=r['z'].astype('float64'); g=D.T@D; g=g.toarray() if hasattr(g,'toarray') else g; h=D.T@y; j=D.T@z
        if G is None: G=g; H=h; J=j
        else: G+=g; H+=h; J+=j
        n+=1
        if n%25==0: print('RIDGE train recordings',n,flush=True)
    assert n>0; alpha=max(float(np.mean(np.diag(G)))*.01,1e-8); G.flat[::len(G)+1]+=alpha
    W=solve(G,H,assume_a='pos'); Wn=solve(G,J,assume_a='pos'); del G,H,J
    data={}; info={'alpha':alpha,'train_recordings':n,'splits':{}}
    for s in SPLITS:
        xs=defaultdict(list); ids=[]; targets=[]; subjects=[]; groups=[]; donors=[]
        for r in factory(s):
            D=r['D']; e=r['epoch']; raw=e(r['y']); z=e(r['z']); p=e(D@W,W); pn=e(D@Wn,Wn)
            assert raw.shape==z.shape==p.shape==pn.shape
            for c,v in zip(CONDS,[raw,z,z-p,z-pn,p,raw-p]): xs[c].append(v.astype('float32'))
            ids.extend(r['labels']); targets.append(r['target']); subjects.extend([r['sub']]*len(raw)); groups.extend([r['group']]*len(raw)); donors.append(str(r['donor']))
        assert ids,s
        X={c:np.concatenate(v) for c,v in xs.items()}; Y=np.concatenate(targets); ids=np.array(ids); subjects=np.array(subjects); groups=np.array(groups)
        # Equal vectors are indistinguishable targets: merge exact duplicate normalized vectors.
        _, first, inv=np.unique(Y,axis=0,return_index=True,return_inverse=True)
        data[s]=dict(X=X,Y=Y[first],I=inv,subject=subjects,group=groups)
        info['splits'][s]={'queries':len(ids),'candidates':len(first),'subjects':sorted(set(subjects)),'groups':len(set(groups)),'donor_hash':hashlib.sha256(repr(donors).encode()).hexdigest(),'shape':list(X['raw'].shape)}
        print('PREPARED',s,info['splits'][s],flush=True)
    # Same raw train channel-wise normalization in every condition; no test fit.
    x=data['train']['X']['raw']; mu=x.mean((0,2),dtype='float64')[None,:,None]; sd=np.maximum(x.std((0,2),dtype='float64'),1e-8)[None,:,None]
    for d in data.values():
        for c in CONDS: d['X'][c]=((d['X'][c]-mu)/sd).astype('float32')
    return data,info

class Encoder(nn.Module):
    def __init__(self,c):
        super().__init__(); self.net=nn.Sequential(nn.Conv1d(c,128,9,padding=4),nn.GroupNorm(8,128),nn.GELU(),nn.Conv1d(128,128,9,stride=2,padding=4),nn.GroupNorm(8,128),nn.GELU(),nn.Conv1d(128,192,7,stride=2,padding=3),nn.GroupNorm(8,192),nn.GELU(),nn.AdaptiveAvgPool1d(8),nn.Flatten(),nn.Dropout(.2),nn.Linear(1536,256),nn.GELU(),nn.Linear(256,384))
    def forward(self,x): return F.normalize(self.net(x),dim=-1)

def train(a,data,out,device):
    banks={s:F.normalize(torch.tensor(d['Y'],device=device),dim=-1) for s,d in data.items()}
    # Fixed candidate panels independent of conditions and model seeds; 5 panels per query.
    panels={}
    for s in ('val','test'):
        d=data[s]; K=len(d['Y']); assert K>=max(a.candidates),(s,K)
        rng=np.random.default_rng(stable(a.split_seed,s,'panels'))
        panels[s]={}
        for k in a.candidates:
            p=[]
            for i in range(K):
                pool=np.delete(np.arange(K),i); p.append(np.stack([np.r_[i,rng.choice(pool,k-1,replace=False)] for _ in range(a.panels)]))
            panels[s][k]=torch.tensor(np.stack(p),device=device)
    summary={}
    for seed in a.seeds:
        result={}
        for c in CONDS:
            seed_all(seed); rng=np.random.default_rng(seed); m=Encoder(data['train']['X'][c].shape[1]).to(device); opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01)
            def evaluate(s,detail=False):
                m.eval(); d=data[s]; b=banks[s]; scores={k:[] for k in a.candidates}; tops={k:[] for k in a.candidates}
                with torch.inference_mode():
                    for start in range(0,len(d['I']),128):
                        end=min(start+128,len(d['I'])); x=torch.tensor(d['X'][c][start:end],device=device); ids=torch.tensor(d['I'][start:end],device=device); v=m(x)
                        for k in a.candidates:
                            cand=b[panels[s][k][ids]]; l=torch.einsum('bd,bpkd->bpk',v,cand)/.07; truth=l[:,:,0]; lp=F.log_softmax(l,dim=-1)[:,:,0]; top=(l<=truth[:,:,None]).all(-1).float()/(l==truth[:,:,None]).sum(-1); scores[k].extend((np.log2(k)+lp/np.log(2)).mean(1).cpu().tolist()); tops[k].extend(top.mean(1).cpu().tolist())
                ret={}
                for k in a.candidates:
                    v=np.array(scores[k]); t=np.array(tops[k]); ret[str(k)]={'bits':float(v.mean()),'top1':float(t.mean()),'chance':1/k,'subject_bits':{str(u):float(v[d['subject']==u].mean()) for u in np.unique(d['subject'])}}
                    if detail: np.savez_compressed(out/f'{seed}_{c}_K{k}.npz',bits=v,top1=t,subject=d['subject'],group=d['group'],label=d['I'])
                return ret
            d=data['train']; b=banks['train']; groups=[np.flatnonzero(d['I']==i) for i in range(len(b))]; best=-np.inf; state=None; bestep=0; history=[]
            for ep in range(1,a.epochs+1):
                m.train(); order=rng.permutation(len(groups)); losses=[]
                for start in range(0,len(order),128):
                    ids=order[start:start+128];
                    if len(ids)<2: continue
                    ix=[rng.choice(groups[i]) for i in ids]; x=torch.tensor(d['X'][c][ix],device=device); y=b[ids]; logits=m(x)@y.T/.07; lab=torch.arange(len(ids),device=device); loss=(F.cross_entropy(logits,lab)+F.cross_entropy(logits.T,lab))/2; opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); losses.append(float(loss.item()))
                assert losses
                v=evaluate('val'); score=v[str(a.primary_k)]['bits']; history.append({'epoch':ep,'loss':float(np.mean(losses)),'val':v}); print(seed,c,ep,'val',score,flush=True)
                if score>best: best=score; bestep=ep; state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
                if ep-bestep>=6: break
            m.load_state_dict(state); test=evaluate('test',True); result[c]={'best_epoch':bestep,'test':test,'history':history}; summary[str(seed)]=result; save(out/'summary.json',summary); print('TEST',seed,c,test,flush=True); del m,opt,state
        save(out/'contrasts.json',{s:{str(k):{'gain':r['subtract']['test'][str(k)]['bits']-r['shuffled']['test'][str(k)]['bits'],'refit_gain':r['refit']['test'][str(k)]['bits']-r['shuffled']['test'][str(k)]['bits'],'top1_gain':r['subtract']['test'][str(k)]['top1']-r['shuffled']['test'][str(k)]['top1']} for k in a.candidates} for s,r in summary.items()})

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--domain',choices=['audio','reading'],required=True); p.add_argument('--task',default='SR'); p.add_argument('--audio-root',default=str(_paths.WORK/'listening')); p.add_argument('--read-root',default=str(_paths.WORK/'reading')); p.add_argument('--minilm',default='sentence-transformers/all-MiniLM-L6-v2'); p.add_argument('--allow-download',action='store_true'); p.add_argument('--out',required=True); p.add_argument('--seeds',nargs='+',type=int,default=[20261208]); p.add_argument('--null-seed',type=int,default=20261208); p.add_argument('--split-seed',type=int,default=20261206); p.add_argument('--epochs',type=int,default=30); p.add_argument('--candidates',nargs='+',type=int,default=[12,32,64]); p.add_argument('--primary-k',type=int,default=12); p.add_argument('--panels',type=int,default=5); a=p.parse_args(); assert a.primary_k in a.candidates and min(a.candidates)>=2
    assert torch.cuda.is_available() and torch.cuda.device_count()==1; device=torch.device('cuda:0'); out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    factory,meta=(audio_factory(a) if a.domain=='audio' else reading_factory(a)); data,info=preprocess(a,factory,meta); save(out/'settings.json',{'args':vars(a),'split':meta,'preprocess':info,'limitations':['audio donors are nonoverlapping within-run segments; reading donors are different sentences of same subject, contiguous crops, no joins','reading predicts all events minus target fixation, not lexical identities of neighboring words','audio cached MiniLM transcript targets; reading MiniLM isolated word targets; verify same checkpoint','audio 3s, reading 600ms; channels and feature designs differ','audio normalization after ridge instead of original before ridge; common protocol','five model seeds conditional on one split and donor draw; candidate panels not independent replicates']}); train(a,data,out,device)
if __name__=='__main__': main()
