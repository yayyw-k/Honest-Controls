import csv,sys,re,numpy as np,collections
d=sys.argv[1]
def load(f):
    return {r['position']:r for r in csv.DictReader(open(f'{d}/{f}',newline=''))}
man=load('matched_manifest.csv'); E=load('eeg_TF_OFF_predictions.csv'); S=load('matched_shuffle_TF_OFF_predictions.csv'); N=load('noise_TF_OFF_predictions.csv')
pos=[p for p in man if man[p]['eligible']=='1']
print('eligible',len(pos))
tok=lambda s: re.findall(r"[a-z0-9']+",s.lower())
def f1(p,t):
    p,t=tok(p),tok(t); c=sum((collections.Counter(p)&collections.Counter(t)).values())
    if not p or not t or c==0: return 0.
    pr,rc=c/len(p),c/len(t); return 2*pr*rc/(pr+rc)
targets=sorted(set(man[p]['target'] for p in pos))
def retr(pred,tgt):
    s=np.array([f1(pred,t) for t in targets]); mine=s[targets.index(tgt)]
    gt=(s>mine).sum(); eq=(s==mine).sum(); return 1.0/ eq if gt==0 else 0.0
res={}
for name,D in [('eeg',E),('shuffle',S),('noise',N)]:
    F=np.array([f1(D[p]['prediction'],man[p]['target']) for p in pos])
    R=np.array([retr(D[p]['prediction'],man[p]['target']) for p in pos])
    res[name]=(F,R); print(name,'F1 %.4f top1 %.4f distinct %d'%(F.mean(),R.mean(),len(set(D[p]['prediction'] for p in pos))))
print('n targets',len(targets),'chance',1/len(targets))
same=np.mean([E[p]['prediction']==S[p]['prediction'] for p in pos]); print('identical EEG vs shuffle output',same)
sent=np.array([man[p]['target'] for p in pos]); subj=np.array([man[p]['subject'] for p in pos])
us,si=np.unique(sent,return_inverse=True); uj,sj=np.unique(subj,return_inverse=True)
rng=np.random.default_rng(1)
def boot(x,B=5000):
    o=[]
    for _ in range(B):
        w=rng.poisson(1,len(us))[si]*rng.poisson(1,len(uj))[sj]; o.append((w*x).sum()/max(w.sum(),1))
    return np.round(np.quantile(o,[.025,.975]),4)
for k,i in [('F1',0),('top1',1)]:
    x=res['eeg'][i]-res['shuffle'][i]; print('eeg-shuffle',k,round(x.mean(),4),boot(x))
    x=res['eeg'][i]-res['noise'][i]; print('eeg-noise',k,round(x.mean(),4),boot(x))
print('subjects',len(uj),'sentences',len(us))
