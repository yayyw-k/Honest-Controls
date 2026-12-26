#!/usr/bin/env python3
"""Master #4/#5. Run inside ~/reading. No large files saved.
Reading: CPU. Listening: physical GPU 3 via CUDA_VISIBLE_DEVICES=3 (optional CPU).
New analysis, not a reproduction of original numbers. See output metadata.
"""
import os, sys, json, pickle, itertools, argparse
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.linalg import eigh
from scipy.io import loadmat, wavfile
from scipy.signal import get_window
from scipy.spatial.distance import cdist

ROOT=Path.cwd(); OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
TAUS=np.logspace(-2.5,.5,13); RNG_SEED=20261201

def save(name,obj):
    p=OUT/name; tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); tmp.replace(p)
    print('SAVED',p,flush=True)

def z(x,axis=0):
    x=np.asarray(x,dtype=np.float32); return (x-x.mean(axis,keepdims=True))/(x.std(axis,keepdims=True)+1e-8)

def normrows(x):
    x=np.asarray(x,dtype=np.float32); x=x-x.mean(-1,keepdims=True); return x/(np.linalg.norm(x,axis=-1,keepdims=True)+1e-8)

def corr(q,t): return normrows(q)@normrows(t).T

def stat(v,ans):
    v=np.asarray(v,dtype=np.float64); a=np.asarray(ans,dtype=int); assert np.isfinite(v).all() and v.ndim==2
    right=v[np.arange(len(v)),a]; scores=np.column_stack([np.log2(v.shape[1])+(right/t-logsumexp(v/t,axis=1))/np.log(2) for t in TAUS]);
    larger=(v>right[:,None]).sum(1); eq=(v==right[:,None]).sum(1); top=(larger==0)/eq
    return len(v),scores.sum(0),float(top.sum())

# stats: subject -> [(fold, count, sum_bits_by_tau, top1_sum), ...]
def summarize(stats,rates=None):
    subs=list(stats); n=len(subs); A=np.zeros((n,2,len(TAUS))); N=np.zeros((n,2)); top=0
    for i,s in enumerate(subs):
        for fold,c,b,t in stats[s]: A[i,fold]+=b; N[i,fold]+=c; top+=t
    assert (N>0).all(), (subs,N)
    # Legacy score tunes tau on evaluated queries. Primary score uses opposite-fold calibration.
    total=A.sum((0,1)); legacy=float(total.max()/N.sum());
    taus=[int(np.argmax(A[:,1-f].sum(0)/N[:,1-f].sum())) for f in (0,1)]
    per=np.array([(A[i,0,taus[0]]+A[i,1,taus[1]])/N[i].sum() for i in range(n)])
    # Fixed-template, fixed-calibration subject bootstrap; does not retrain templates.
    ix=np.random.default_rng(RNG_SEED).integers(0,n,size=(5000,n)); ci=np.quantile(per[ix].mean(1),[.025,.975]);
    out={'bits':float(per.mean()),'ci95':ci.tolist(),'legacy_pooled_tuned_bits':legacy,'tau_by_eval_fold':[float(TAUS[k]) for k in taus], 'subjects':subs,'queries':int(N.sum()),'queries_per_subject':{s:int(N[i].sum()) for i,s in enumerate(subs)},'top1':float(top/N.sum()),'subject_bits':dict(zip(subs,per.tolist())), 'ci_scope':'query-subject bootstrap conditional on fixed overlapping templates and calibrated temperatures; not independent template resampling'}
    if rates is not None:
        rr=np.array([rates[s] for s in subs]); val=per*rr
        out.update(bits_per_sec=float(val.mean()),bits_per_sec_ci95=np.quantile(val[ix].mean(1),[.025,.975]).tolist(),evaluated_words_per_recorded_sec=dict(zip(subs,rr.tolist())),bits_per_sec_definition='bits per evaluated word times evaluated word count / valid recorded duration; coverage-adjusted, not continuous decoder bitrate')
    return out

def block_eval(M,kind='eeg',masks=None,seconds=None):
    """M: subject -> aligned features [key, feature]; exactly 10 subjects, exactly 64 candidates."""
    subs=list(M); assert len(subs)==10
    n=len(M[subs[0]]); assert n>=128
    order=np.random.default_rng(RNG_SEED).permutation(n)[:n//64*64].reshape(-1,64)
    M={s:z(M[s]) for s in subs}; stats={s:[] for s in subs}
    allsum=sum(M.values())
    for s in subs:
        T=(allsum-M[s])/9; Q=M[s]
        if masks is not None:
            keep=np.sort(np.argsort(np.mean([masks[t] for t in subs if t!=s],axis=0))[:85]); cols=(keep[:,None]*12+np.arange(12)).ravel(); Q=Q[:,cols]; T=T[:,cols]
        for b,ids in enumerate(order):
            q,t=Q[ids],T[ids]; v=corr(q,t) if kind=='eeg' else -cdist(q,t,'sqeuclidean')/q.shape[1]
            stats[s].append((b%2,*stat(v,np.arange(64))))
    rates=None if seconds is None else {s:len(order)*64/seconds[s] for s in subs}
    return summarize(stats,rates)

def reading():
    out={'method':{'subjects':'first 10 sorted subject IDs, fixed before signal scoring','candidates':64,'templates':9,'window_ms':[0,600],'baseline_ms':[-100,0],'bins_ms':50,'frequency_hz':[.5,15],'candidate_sampling':'same seeded random disjoint 64-word blocks from shared unique stimulus occurrence keys in each task; identical across variants','residual':'deconvolution + shared 85-channel mask selected using only nine template subjects eye_r; not complete eye artifact removal','normalization':'within subject across eligible shared words','duration':'total valid rawData sentence recording samples /500; coverage-adjusted rate','limitations':'reading fixation onset vs listening word onset; Butterworth vs FIR; different channel layouts, corpora, referencing and coverage'}}
    for task in ['SR','NR','TSR']:
        paths=sorted((ROOT/'frp_matched').glob(f'{task}_*.npz'))[:10]; assert len(paths)==10
        raw,dec,et,eye,seconds,keys={},{},{},{},{},{}
        for p in paths:
            s=p.stem.split('_',1)[1]; q=ROOT/'frp_deconv_matched'/p.name
            texts=[x['text'] for x in pickle.load(open(ROOT/'features'/f'{task}_{s}.pkl','rb'))]
            def load(p):
                with np.load(p) as d:
                    fr=d['frp']; f=fr[:,:,2:].reshape(len(fr),-1); e=d['et'][:,:8]; k=[(texts[int(i)],int(j),str(w).lower()) for i,j,w in zip(d['sent'],d['widx'],d['word'])]
                    return f,e,k,d['eye_r'] if 'eye_r' in d else None
            f,e,k,_=load(p); g,h,l,eye[s]=load(q)
            def unique_map(K,F,E):
                m={}; dup=set()
                for i,key in enumerate(K):
                    if key in m: dup.add(key)
                    if np.isfinite(F[i]).all() and np.isfinite(E[i]).all() and any(c.isalpha() for c in key[2]): m[key]=i
                return {a:b for a,b in m.items() if a not in dup}
            a,b=unique_map(k,f,e),unique_map(l,g,h); shared=set(a)&set(b)
            raw[s]=(f,a); dec[s]=(g,b); et[s]=(e,a); keys[s]=shared
            src=ROOT/'data'/'zuco1'/task/f'results{s}_{task}.mat'; assert src.exists(),src
            mat=loadmat(src,squeeze_me=True,struct_as_record=False,variable_names=['sentenceData'])['sentenceData']; dur=0
            for sent in np.atleast_1d(mat):
                r=np.asarray(sent.rawData)
                if r.ndim==2 and r.shape[0]==105 and r.shape[1]>30 and np.isfinite(r).all(): dur+=r.shape[1]/500
            del mat; assert dur>0; seconds[s]=dur
            print('READ',task,s,'shared valid',len(shared),'seconds',dur,flush=True)
        common=sorted(set.intersection(*keys.values())); print('READ COMMON',task,len(common),flush=True)
        def align(D): return {s:F[[m[k] for k in common]] for s,(F,m) in D.items()}
        out[task]={'common_words_before_block_trim':len(common),'recorded_seconds':seconds,'raw':block_eval(align(raw),seconds=seconds),'eye_tracking':block_eval(align(et),'confound',seconds=seconds),'resid':block_eval(align(dec),masks=eye,seconds=seconds)}
        save('master4_reading.json',out)

class Backend:
    def __init__(self,gpu):
        self.gpu=gpu
        if gpu:
            assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0','Must select physical GPU 0 only'
            import torch
            self.t=torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1
            print('GPU',torch.cuda.get_device_name(0),flush=True)
    def arr(self,x): return self.t.as_tensor(x,dtype=self.t.float64,device='cuda:0') if self.gpu else np.asarray(x,dtype=np.float64)
    def cpu(self,x): return x.detach().cpu().numpy() if self.gpu else x
    def gram(self,x): return self.cpu(x.T@x)
    def cross(self,x,y): return self.cpu(x.T@self.arr(y))
    def pred(self,x,w): return self.cpu(x@self.arr(w))

def mel(x,fs,T):
    # 25-ms Hann window, 10-ms hop on original-rate audio; 16 triangular mel filters.
    x=np.asarray(x,dtype=np.float64); x=x.mean(1) if x.ndim==2 else x
    n=int(round(.025*fs)); nfft=1<<(n-1).bit_length(); freqs=np.fft.rfftfreq(nfft,1/fs)
    to_mel=lambda f:2595*np.log10(1+f/700); from_mel=lambda m:700*(10**(m/2595)-1)
    edges=from_mel(np.linspace(to_mel(80),to_mel(min(8000,fs*.45)),18)); W=np.array([np.maximum(0,np.minimum((freqs-a)/(b-a),(c-freqs)/(c-b))) for a,b,c in zip(edges[:-2],edges[1:-1],edges[2:])]).T
    padded=np.pad(x,(n//2,n//2+int(np.ceil(fs/100))+2)); win=get_window('hann',n,fftbins=True); out=[]
    for start in range(0,T,1000):
        t=np.rint(np.arange(start,min(T,start+1000))*fs/100).astype(int); frames=padded[t[:,None]+np.arange(n)]*win
        power=np.abs(np.fft.rfft(frames,n=nfft,axis=1))**2; out.append(np.log1p(power@W))
    return np.vstack(out)

def lagged(S):
    S=np.asarray(S,dtype=np.float64); S=(S-S.mean(0))/(S.std(0)+1e-8); T,C=S.shape; X=np.zeros((T,51*C))
    for i in range(51): X[i:,i*C:(i+1)*C]=S[:T-i]
    return X

def fit_predict(X,ys,B,cache):
    """Original ridge/GCV math via centered Gram sufficient statistics, leave-one-run-out."""
    stats={}; views={}
    profile=tuple((r,len(y)) for r,y in sorted(ys.items()))
    shared=cache.get(profile)
    if shared is None:
        if len(cache)>=2: cache.clear()
        shared={"grams":{},"eigs":{}}; cache[profile]=shared
    for r,y in ys.items():
        x=X[r][:len(y)]; views[r]=x; yy=np.asarray(y,dtype=np.float64)
        if r not in shared["grams"]: shared["grams"][r]=(B.cpu(x.sum(0)),B.gram(x))
        sx,g=shared["grams"][r]
        stats[r]=(len(y),sx,yy.sum(0),g,B.cross(x,yy),float((yy*yy).sum()))
    tot=[sum(t[i] for t in stats.values()) for i in range(6)]; preds={}; alphas={}
    for r,y in ys.items():
        n,sx,sy,g,xy,yy=[a-b for a,b in zip(tot,stats[r])]; mx=sx/n; my=sy/n
        g=g-n*np.outer(mx,mx); g=(g+g.T)*.5; xy=xy-n*np.outer(mx,my); yy=yy-n*(my@my)
        if r not in shared["eigs"]:
            lam,V=eigh(g,check_finite=False); shared["eigs"][r]=(np.maximum(lam,0),V)
        lam,V=shared["eigs"][r]; U=V.T@xy; q=(U*U).sum(1)/np.maximum(lam,1e-12); q[lam<max(1e-10,lam.max()*1e-12)]=0
        best=(np.inf,None)
        for a in np.logspace(-1,6,15):
            d=lam/(lam+a); rss=max(0,yy-np.sum((2*d-d*d)*q)); score=n*rss/(n-d.sum())**2
            if score<best[0]:best=(score,a)
        a=best[1]; w=V@(U/(lam+a)[:,None]); pred=B.pred(views[r],w)+my-mx@w
        preds[r]=pred.astype(np.float32); alphas[r]=float(a)
    return preds,alphas

def words_epoch(y,on):
    idx=np.rint(np.asarray(on)*100).astype(int); idx=idx[(idx>=10)&(idx+60<=len(y))]
    a=y[idx[:,None]+np.arange(-10,60)]; a=a[:,10:]-a[:,:10].mean(1,keepdims=True); return a.reshape(len(idx),12,5,-1).mean(2).transpose(0,2,1).reshape(len(idx),-1).astype(np.float32)

def seg_epoch(y):
    n=len(y)//300; a=y[:n*300].reshape(n,150,2,-1).mean(2).transpose(0,2,1).reshape(n,-1); return normrows(a)

def word_cov(st,idx):
    out=[]
    for i in idx:
        a,b=st['w_on'][i],st['w_off'][i]; t=int(round(a*100)); end=min(len(st['env']),max(t+1,int(round(b*100))))
        out.append([b-a,st['env'][t:end].mean(),st['onset'][t:t+10].max(),st['env'][t-20:t].mean() if t>=20 else st['env'][:t].mean(),a/float(st['dur'])])
    return np.array(out,dtype=np.float32)

def nearest(A,K):
    A=z(A); D=cdist(A,A,'sqeuclidean'); np.fill_diagonal(D,-1); C=np.argsort(D,axis=1,kind='stable')[:,:K]; assert np.all(C[:,0]==np.arange(len(A))); return C

def cohort_eval(D,subs,variant,kind,matched=False,cov=None):
    stats={s:[] for s in subs}; runs=sorted(set.intersection(*(set(D[s][variant]) for s in subs)))
    for r in runs:
        n=min(len(D[s][variant][r]) for s in subs); assert n>=3
        if matched:
            # Acoustic nearest negatives within run, no EEG used for candidate selection.
            C=nearest(cov[r][:n],min(12,n)); groups=None
        else: groups=[np.arange(n)] if kind=='seg' else [np.arange(i,min(i+12,n)) for i in range(0,n,12) if min(i+12,n)-i>=3]
        F={s:D[s][variant][r][:n] for s in subs}; total=sum(F.values())
        for s in subs:
            T=(total-F[s])/(len(subs)-1); Q=F[s]
            if matched:
                # Compute only selected candidates, not a huge full word matrix.
                q=normrows(Q); t=normrows(T); v=np.einsum('nd,nkd->nk',q,t[C],optimize=True); stats[s].append((r%2,*stat(v,np.zeros(n,int))))
            else:
                for g in groups: stats[s].append((r%2,*stat(corr(Q[g],T[g]),np.arange(len(g)))))
    return summarize(stats)

def pair_summary(a,b,pa,pb):
    d=np.array([a['subject_bits'][s]-b['subject_bits'][t] for s,t in zip(pa,pb)]); rng=np.random.default_rng(RNG_SEED); boot=d[rng.integers(0,len(d),size=(5000,len(d)))].mean(1); null=np.array([(d*np.array(sign)).mean() for sign in itertools.product([-1,1],repeat=len(d))]); obs=d.mean()
    return {'difference_bits':float(obs),'ci95':np.quantile(boot,[.025,.975]).tolist(),'paired_subject_differences':d.tolist(),'signflip_p_one_sided':float(np.mean(null>=obs-1e-15)),'signflip_p_two_sided':float(np.mean(np.abs(null)>=abs(obs)-1e-15)),'caution':'four pairs; conditional on shared templates and calibration; minimum two-sided exact p=0.125, not decisive population evidence'}

def listening(gpu):
    B=Backend(gpu); result={'method':{'lag_ms':[0,500],'ridge':'leave-one-run-out; original GCV alpha grid; Gram sufficient statistics','features':'original envelope + original onset retained (rather than redundant prior band-derived onset), 16 triangular mel bands (80-8000 Hz, 25ms Hann, 10ms hop, log1p power), positive mel spectral flux edge, phoneme and word onset +17 phonetic indicators (reused); 38 columns','feature_rate':100,'candidate_matching':'12 nearest acoustic summaries within run, includes target; same candidates across raw/basic/extended','reverse_annotations':'physical interval reversal, not perceived phonemes','primary_bits':'opposite-fold temperature calibration; legacy tuned score also reported','limitations':'original timing crop; Subject03 Run01 extra length not independently aligned; mel parameters and matched candidate distance are implementation choices'}}
    group4={'fwd':['sub-05','sub-06','sub-07','sub-10'],'rev':['sub-04','sub-06','sub-08','sub-10']}
    picks=[json.loads((OUT/f'broderick_matched_fwd{k}.json').read_text())[f'n10_fwd{k}_subs'] for k in range(3)]
    for cond in ['fwd','rev']:
        folder=ROOT/f'bro_feat_{cond}'; stims={r:dict(np.load(folder/f'stim_run-{r:02d}.npz')) for r in range(1,21)}; subs=sorted({p.name.split('_')[0] for p in folder.glob('sub-*_run-*.npz')}); assert len(subs)==(19 if cond=='fwd' else 10)
        # Design matrices reused across subjects and kept in memory only.
        X0={}; X1={}; ac={}; segcov={}; wordcov={}
        for r,st in stims.items():
            T=len(st['env'])
            with np.load(ROOT/'bro_feat_mel'/f'{cond}_run-{r:02d}.npz') as d:
                names=list(d['names']); A=d['X']; assert A.shape==(T,37) and int(d['fs'])==100
                assert names[:16]==[f'mel_{i+1}' for i in range(16)] and names[16:20]==['spectral_edge','acoustic_onset','phoneme_onset','word_onset']
            S0=np.column_stack([st['env'],st['onset']]); S1=np.column_stack([S0,A[:,:17],A[:,18:]]); assert S1.shape==(T,38) and np.isfinite(S1).all()
            X0[r]=B.arr(lagged(S0)); X1[r]=B.arr(lagged(S1)); ac[r]=S1
            n=T//300; a=S1[:n*300,:19].reshape(n,300,-1); segcov[r]=np.column_stack([a.mean(1),a.std(1)])
            print('DESIGN',cond,r,S1.shape,flush=True)
        # Compute per-run common lengths and word indices once (all subjects) for comparable variants.
        lens={r:min([len(stims[r]['env'])]+[np.load(folder/f'{s}_run-{r:02d}.npz')['eeg'].shape[1] for s in subs]) for r in stims}; inds={}
        if cond=='fwd':
            for r,st in stims.items():
                t=np.rint(st['w_on']*100).astype(int); inds[r]=np.where((t>=10)&(t+60<=lens[r])&np.array([any(c.isalpha() for c in str(w)) for w in st['word']]))[0]
                wc=word_cov(st,inds[r]);
                # acoustic matching based on time-local mel, envelope, onset and duration; no absolute position.
                local=[]
                for i in inds[r]:
                    a=int(round(st['w_on'][i]*100)); b=min(len(ac[r]),max(a+1,int(round(st['w_off'][i]*100)))); p=ac[r][a:b,:19]; local.append(np.r_[p.mean(0),p.std(0)])
                wordcov[r]=np.column_stack([wc[:,:4],np.array(local)])
        DS={}; DW={}; Wconf={}; trfs={}; cache0={}; cache1={}
        for s in subs:
            ys={}
            for r in stims:
                with np.load(folder/f'{s}_run-{r:02d}.npz') as d:
                    assert float(d['align_ratio'])>=3; y=d['eeg'].T[:min(d['eeg'].shape[1],len(stims[r]['env']))]; ys[r]=z(y)
            p0,a0=fit_predict(X0,ys,B,cache0); p1,a1=fit_predict(X1,ys,B,cache1); DS[s]={k:{} for k in ['raw','basic','extended','prediction_only','shuffle_minus_prediction']}; DW[s]={k:{} for k in ['raw','basic','extended']}; Wconf[s]={}; trfs[s]={'basic_r':{},'extended_r':{},'basic_alpha':a0,'extended_alpha':a1}
            for r,y in ys.items():
                for name,p in [('basic',p0[r]),('extended',p1[r])]:
                    yy=z(y); pp=z(p); trfs[s][name+'_r'][r]=float((yy*pp).mean())
                for k,v in [('raw',y),('basic',y-p0[r]),('extended',y-p1[r])]:
                    DS[s][k][r]=seg_epoch(v)
                    if cond=='fwd': DW[s][k][r]=words_epoch(v,stims[r]['w_on'][inds[r]])
                rng = np.random.default_rng(
                    np.random.SeedSequence([
                        RNG_SEED, int(s.split('-')[-1]), r,
                        int(cond == 'rev')
                    ])
                )
                nseg = len(y)//300
                assert nseg > 1
                shift = int(rng.integers(1,nseg))
                shuffled = np.roll(y[:nseg*300], shift*300, axis=0)

                DS[s]['prediction_only'][r] = seg_epoch(p1[r])
                DS[s]['shuffle_minus_prediction'][r] = seg_epoch(
                    shuffled - p1[r][:len(shuffled)]
                )

                if cond=='fwd': Wconf[s][r]=word_cov(stims[r],inds[r])
            # Original word normalization is across a subject's full word-feature matrix.
            if cond=='fwd':
                for k in DW[s]:
                    rr=sorted(DW[s][k]); arr=z(np.vstack([DW[s][k][r] for r in rr])); off=0
                    for r in rr: n=len(DW[s][k][r]); DW[s][k][r]=arr[off:off+n]; off+=n
            print('TRF',cond,s,'basic',np.mean(list(trfs[s]['basic_r'].values())),'extended',np.mean(list(trfs[s]['extended_r'].values())),flush=True)
        del X0,X1,ac,cache0,cache1
        if gpu: B.t.cuda.empty_cache()
        groups={'same4':group4[cond]}; groups.update({f'fwd{k}':p for k,p in enumerate(picks)} if cond=='fwd' else {'rev10':subs}); groups['all']=subs
        R={'trf':trfs,'segment':{},'word':{}}
        for name,ss in groups.items():
            R['segment'][name]={k:{'original_pool':cohort_eval(DS,ss,k,'seg'), 'acoustic_matched':cohort_eval(DS,ss,k,'seg',True,segcov)} for k in ['raw','basic','extended','prediction_only','shuffle_minus_prediction']}
            print('SEGMENT',cond,name,flush=True)
        if cond=='fwd':
            R['word']={k:{'original_pool':cohort_eval(DW,subs,k,'word'),'acoustic_matched':cohort_eval(DW,subs,k,'word',True,wordcov)} for k in ['raw','basic','extended']}
            ss=picks[0]; sec={s:sum(lens.values())/100 for s in ss};
            # #4 same number of candidates, template subjects, window, candidate construction as reading.
            m4={'method':{'subjects':ss,'candidates':64,'templates':9,'window_ms':[0,600],'baseline_ms':[-100,0],'frequency_hz':[.5,15],'candidate_sampling':'same seeded random disjoint blocks as reading','rate':'evaluated words / common valid audio duration','limitations':'all-forward shared word intersection, different corpora, channel layouts and filters'}}
            for k in ['raw','basic','extended']:
                m4[k]=block_eval({s:np.vstack([DW[s][k][r] for r in sorted(stims)]) for s in ss},seconds=sec)
            m4['acoustic']=block_eval({s:np.vstack([Wconf[s][r] for r in sorted(stims)]) for s in ss},'confound',seconds=sec)
            save('master4_listening_artifact_rerun.json',m4)
        result[cond]=R; save('master5_artifact_controls.json',result)
        del DS,DW,Wconf
    result['paired_same4']={k:{pool:pair_summary(result['fwd']['segment']['same4'][k][pool],result['rev']['segment']['same4'][k][pool],group4['fwd'],group4['rev']) for pool in ['original_pool','acoustic_matched']} for k in ['raw','basic','extended']}
    result['artifact_control_method'] = {
        'prediction_only': 'extended TRF prediction',
        'shuffle_minus_prediction': 'independent within-subject within-run circular shift of EEG in 3-second blocks minus aligned prediction',
        'scope': 'segment-level retrieval',
        'seed': RNG_SEED
    }
    save('master5_artifact_controls.json',result); print('MASTER 5 ARTIFACT CONTROL COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('part',choices=['reading','listening']); p.add_argument('--gpu3',action='store_true'); a=p.parse_args();
    if a.part=='reading': reading(); print('MASTER 4 READING COMPLETE',flush=True)
    else: listening(a.gpu3)
