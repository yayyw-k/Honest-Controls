"""Y9 continuous-label null, original master4 scoring and exact label-independent deconv solve."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import os,sys,json,csv,hashlib,datetime,shutil,pickle,runpy,zipfile
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter,sosfiltfilt
H=_paths.WORK;ROOT=H/'reading';OUT=H/'followup/E_B_reading_floor/deconv_null_Y9'
MASTER=_paths.code('master5_artifact_controls.py');DECONV=_paths.code('frp_deconv_matched.py')
SEEDS=(20261222,20261223,20261224);RHOS=(.001,.003,.01);TASKS=('SR','NR','TSR');NMAP=20
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 p=OUT/p;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(p)
def read(p):return json.loads(Path(p).read_text())
def table(name,rows):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def source():
 assert sha(MASTER)=='cb981f4aff9e481cf26ed42fc867117aff6860eb806d32fca44ab80bb8831cc0'
 assert sha(DECONV)=='7a48fc37980fc6bf7c1c65285b27720f3f5222e27207d7529fde90185ebaa73c'
 ns={'__file__':str(DECONV),'__name__':'y9_deconv'}
 s=DECONV.read_text();a='        R = sosfiltfilt(sos, R, axis=1)';assert s.count(a)==1
 s=s.replace(a,'        R = inject_continuous(si, s, R, ev)\n'+a)
 a='beta = np.linalg.solve(XtX + lam * np.eye(len(XtX)), XtY)';assert s.count(a)==1
 s=s.replace(a,'beta = refit_identical(XtX + lam * np.eye(len(XtX)), XtY)')
 exec(compile(s,str(DECONV),'exec'),ns);return ns
def archived(task):
 data={};sets=[];texts={};eye={}
 for p in sorted((ROOT/'frp_matched').glob(f'{task}_*.npz'))[:10]:
  s=p.stem.split('_',1)[1];q=ROOT/'frp_deconv_matched'/p.name
  with (ROOT/'features'/f'{task}_{s}.pkl').open('rb') as f:texts[s]=[x['text'] for x in pickle.load(f)]
  def load(path):
   with np.load(path,allow_pickle=False) as z:
    F=z['frp'];E=z['et'][:,:8];keys=[(texts[s][int(i)],int(j),str(w).lower()) for i,j,w in zip(z['sent'],z['widx'],z['word'])]
    d={};dup=set()
    for i,k in enumerate(keys):
     if k in d:dup.add(k)
     if np.isfinite(F[i]).all() and np.isfinite(E[i]).all() and any(c.isalpha() for c in k[2]):d[k]=i
    return F,{k:i for k,i in d.items() if k not in dup},z['eye_r'] if 'eye_r' in z else None
  fr,a,_=load(p);fd,b,eye[s]=load(q);sets.append(set(a)&set(b));data[s]=(fd,b,q)
 assert len(data)==10
 common=sorted(set.intersection(*sets));assert len(common)>=128
 return data,common,texts,eye
def maps_for(common,subs,task):
 n=len(common);w=np.array([k[2] for k in common]);lens=np.array([len(t) for t in w]);bins=np.digitize(lens,[4,7,10]);maps={};rates=[]
 rng=np.random.default_rng(np.random.SeedSequence([20261222,TASKS.index(task)]))
 for rep in range(NMAP):
  for s in subs:
   p=np.arange(n)
   for b in sorted(set(bins)):
    ids=np.flatnonzero(bins==b);blocks=defaultdict(list)
    for j in ids:blocks[w[j]].append(int(j))
    bb=list(blocks.values());rng.shuffle(bb)
    for x in bb:rng.shuffle(x)
    a=np.array([i for x in bb for i in x],int);mx=max(map(len,bb))
    if len(a)>1:
     shift=int(rng.integers(mx,len(a)-mx+1)) if mx*2<=len(a) else len(a)-mx
     p[a]=np.roll(a,shift)
   assert np.array_equal(np.sort(p),np.arange(n)) and np.array_equal(bins[p],bins)
   maps[rep,s]=p;rates.append(dict(rep=rep,subject=s,changed_occurrence=float(np.mean(p!=np.arange(n))),changed_lexical=float(np.mean(w[p]!=w))))
 return maps,rates
def run():
 assert not OUT.exists() and not (H/'Y9_results.zip').exists()
 assert shutil.disk_usage(H).free>=10*1024**3
 OUT.mkdir();shutil.copy2(__file__,OUT/'y9.py')
 write('design.json',dict(post_hoc=True,created=datetime.datetime.now().astimezone().isoformat(),tasks=TASKS,source_sha256={p.name:sha(p) for p in (MASTER,DECONV,Path(__file__))},donor_maps=20,seed=20261222,length_bins='character count 1–3, 4–6, 7–9, 10+; within subject and common eligible stimulus occurrences; maximal lexical swaps; fixed maps across doses',scope='permute occurrence identity and lexical label, not EEG, fixation timing, duration, covariates or event grouping; outside common scoring pool unchanged',deconv='same original code and ridge; label not a design covariate. Re-solve identical normal equations for each 20 donor labels, verify equal beta, reuse corrected waveform (mathematically identical) and rebuild templates each map',positive='SR only, Y5 shared rank-one waveform construction, seeds 20261222–24; newly generated table from sorted full SR lexical vocabulary; add at all measured fixations simultaneously before filter, sum overlaps, re-fit deconv and recompute ocular channel statistic; no timing re-detection after injection',calibration='per subject, disjoint sentence texts outside common evaluation keys; continuous raw-signal and summed component variance averaged over sentences; shared code table and train amplitude only',rho=RHOS,metrics=['top1','opposite-fold calibrated log-score'],bootstrap='5000 crossed paired subjects x lexical word type; logscore conditional on fixed opposite-fold calibration; positive seeds crossed',decision='paired observed minus mean donor null CI lower>0; no equivalence claim',limits='scope restricted to eligible common occurrences and SR positive control; repeated solve rather than redundant identical waveform extraction; waveform family same as Y5 but table vocabulary may differ'))
 os.chdir(ROOT);m=runpy.run_path(str(MASTER),run_name='y9_master');ref=read(ROOT/'results/master4_reading.json');d=source()
 res=[];all_delta={};diag=[];rngboot=np.random.default_rng(20261215)
 def refit(A,B):
  beta=np.linalg.solve(A,B)
  for _ in range(NMAP):
   q=np.linalg.solve(A,B);assert np.allclose(q,beta,atol=1e-11,rtol=1e-10)
  return beta
 d['refit_identical']=refit
 for task,positive in [(t,False) for t in TASKS]+[("SR",True)]:
  archived_data,common,texts,eye0=archived(task);subs=list(archived_data);n=len(common)
  assert subs==ref[task]['resid']['subjects'] and n==ref[task]['common_words_before_block_trim']
  panel=np.random.default_rng(m['RNG_SEED']).permutation(n)[:n//64*64].reshape(-1,64);flat=panel.ravel();word=np.array([k[2] for k in common]);maps,rates=maps_for(common,subs,task)
  write(f'{task}_map_stats.json',rates);np.savez_compressed(OUT/f'{task}_maps.npz',**{f'{r}_{s}':v for (r,s),v in maps.items()})
  vocab=set()
  if positive:
   for s in subs:
    src=ROOT/'data/zuco1'/task/f'results{s}_{task}.mat'
    for sent in np.atleast_1d(loadmat(src,squeeze_me=True,struct_as_record=False)['sentenceData']):
     for w in np.atleast_1d(sent.word):
      if hasattr(w,'content'):vocab.add(str(w.content).lower())
  tabs={}
  sos=butter(4,[.5,15],btype='bandpass',fs=500,output='sos')
  for seed in SEEDS if positive else ():
   rg=np.random.default_rng(seed);tabs[seed]={w:(rg.normal(size=105),sosfiltfilt(sos,rg.normal(size=300))) for w in sorted(vocab)}
  variants=[(seed,rho) for seed in SEEDS for rho in RHOS] if positive else [(0,0.)]
  for seed,rho in variants:
   print('RUNNING',task,seed,rho,flush=True);M={};eye={}
   for s in subs:
    path=ROOT/'data/zuco1'/task/f'results{s}_{task}.mat'
    if rho:
     tab=tabs[seed]
     def component(sent,R,ev):
      J=np.zeros_like(R);ww=np.atleast_1d(sent.word)
      for k,wi in enumerate(ev['word']):
       if wi<0 or not ev['measured'][k] or not np.isfinite(ev['onset'][k]):continue
       w=str(ww[int(wi)].content).lower();u,v=tab[w];a=int(round(ev['onset'][k]));b=min(a+300,R.shape[1])
       if a>=0 and b>a:J[:,a:b]+=u[:,None]*v[None,:b-a]
      return J
     cal=set(k[0] for k in common);base=[];comp=[]
     for si,sent in enumerate(np.atleast_1d(loadmat(path,squeeze_me=True,struct_as_record=False)['sentenceData'])):
      if texts[s][si] in cal:continue
      R=np.asarray(sent.rawData,float)
      if R.ndim!=2 or R.shape[0]!=105 or R.shape[1]<=30 or not np.isfinite(R).all() or not isinstance(sent.word,np.ndarray) or not sent.word.size:continue
      ev=d['sentence_events'](sent,R)
      if ev is None:continue
      J=component(sent,R,ev);base.append((R.var(axis=1).mean(),R.shape[1]));comp.append((J.var(axis=1).mean(),R.shape[1]))
     assert len(base)>=2 and len(base)==len(comp),(task,s,'calibration coverage')
     bv=np.average([v for v,n in base],weights=[n for v,n in base]);cv=np.average([v for v,n in comp],weights=[n for v,n in comp]);assert bv>0 and cv>0
     amp=float(np.sqrt(rho/(1-rho)*bv/cv));evb=[];evc=[]
     def inject(si,sent,R,ev):
      J=component(sent,R,ev)
      if texts[s][si] in cal:evb.append((R.var(axis=1).mean(),R.shape[1]));evc.append(((amp*J).var(axis=1).mean(),R.shape[1]))
      return R+amp*J
    else:
     def inject(si,sent,R,ev):return R
    d['inject_continuous']=inject
    F,E,W,Er,beta,st=d['one'](path);lookup={};dups=set()
    for i,(si,wi,w) in enumerate(W):
     k=(texts[s][si],int(wi),str(w).lower())
     if k in lookup:dups.add(k)
     if np.isfinite(F[i]).all() and np.isfinite(E[i,:8]).all() and any(c.isalpha() for c in k[2]):lookup[k]=i
    assert not (set(common)&dups) and set(common)<=set(lookup)
    idx=[lookup[k] for k in common];M[s]=F[idx,:,2:].reshape(n,-1);eye[s]=Er
    if not rho:
     old,ix,_=archived_data[s];assert np.allclose(F[idx],old[[ix[k] for k in common]],atol=1e-5,rtol=1e-6) and np.allclose(Er,eye0[s],atol=1e-6),('natural replay failed',task,s)
    else:
     vb=np.average([v for v,n in evb],weights=[n for v,n in evb]);vc=np.average([v for v,n in evc],weights=[n for v,n in evc]);diag.append(dict(task=task,seed=seed,rho=rho,subject=s,calibration_sentences=len(base),amplitude=amp,realized_calibration_rho=float(amp**2*cv/(bv+amp**2*cv)),realized_eval_rho=float(vc/(vb+vc))));table('dose.csv',diag)
    print('EXTRACTED',task,seed,rho,s,flush=True)
   def evaluate(X):
    Z={s:m['z'](X[s]) for s in subs};tot=sum(Z.values());scores=[]
    for s in subs:
     keep=np.sort(np.argsort(np.mean([eye[t] for t in subs if t!=s],axis=0))[:85]);cols=(keep[:,None]*12+np.arange(12)).ravel();Q=Z[s][:,cols];T=((tot-Z[s])/9)[:,cols];v=np.array([m['corr'](Q[ids],T[ids]) for ids in panel],float);scores.append(v)
    V=np.asarray(scores);right=V[:,:,np.arange(64),np.arange(64)]
    top=((V>right[:,:,:,None]).sum(-1)==0)/(V==right[:,:,:,None]).sum(-1)
    from scipy.special import logsumexp
    allb=np.stack([np.log2(64)+(right/t-logsumexp(V/t,axis=-1))/np.log(2) for t in m['TAUS']],axis=-1)
    fold=np.arange(len(panel))%2;tau=[int(np.argmax(allb[:,fold!=i].mean((0,1,2)))) for i in (0,1)]
    bits=np.empty_like(top)
    for i in (0,1):bits[:,fold==i]=allb[...,tau[i]][:,fold==i,:]
    return np.stack((top.reshape(10,-1),bits.reshape(10,-1)))
   obs=evaluate(M)
   if not rho:
    assert np.allclose([obs[0].mean(),obs[1].mean()],[ref[task]['resid']['top1'],ref[task]['resid']['bits']],atol=1e-8),('master4 score replay',task)
   null=np.mean([evaluate({s:M[s][maps[r,s]] for s in subs}) for r in range(NMAP)],axis=0)
   delta=obs-null
   all_delta[task,seed,rho]=delta
   for i,metric in enumerate(('top1','bits')):
    res.append(dict(task=task,seed=seed,rho=rho,metric=metric,observed=float(obs[i].mean()),null_mean=float(null[i].mean()),gap=float(delta[i].mean()),queries=int(delta[i].size)))
   table('results.csv',res)
   np.savez_compressed(OUT/f'{task}_{seed}_{rho}_delta.npz',delta=delta)
   write(f'{task}_words.json',word[flat].tolist())
   print('FINISHED',task,seed,rho,flush=True)
  # Fixed paired crossed bootstrap; equally weight waveform seeds.
  uq,wi=np.unique(word[flat],return_inverse=True);ng=len(uq);den=np.bincount(wi,minlength=ng)
  contrast=[]
  for rho in ([0.]+list(RHOS) if positive else [0.]):
   a=np.stack([all_delta[task,seed,rho] for seed in (SEEDS if rho else (0,))])
   for j,metric in enumerate(('top1','bits')):
    g=np.array([[np.bincount(wi,weights=v,minlength=ng) for v in mat[j]] for mat in a]);bb=[]
    while len(bb)<5000:
     sw=np.bincount(rngboot.integers(10,size=10),minlength=10);ww=np.bincount(rngboot.integers(ng,size=ng),minlength=ng);dn=sw.sum()*(den@ww)
     if dn:bb.append(float(np.einsum('i,ij,j->',sw,g[rngboot.integers(len(g),size=len(g))].mean(0),ww)/dn))
    lo,hi=np.quantile(bb,[.025,.975]);contrast.append(dict(task=task,rho=rho,metric=metric,mean=float(a[:,j].mean()),ci_low=float(lo),ci_high=float(hi),detected=bool(lo>0)))
  table(f'{task}_contrasts.csv',contrast)
 write('COMPLETE.json',dict(execution_status='COMPLETE',natural_tasks=3,positive_SR_conditions=9,scientific_validation='PENDING'))
 with zipfile.ZipFile(H/'Y9_results.zip','x',zipfile.ZIP_DEFLATED) as z:
  for p in OUT.iterdir():
   if p.is_file():z.write(p,p.name)
 print('Y9 COMPLETE',flush=True)
if __name__=='__main__':run()
