"""R6 candidate legacy scaling_v2 protocol + paired synthetic lexical key. Fail closed on baseline mismatch."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import argparse,csv,hashlib,json,sys,importlib.util
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import torch
from torch import nn
H=_paths.WORK; ROOT=H/'reading'; OUT=H/'followup'/'R6'
def main():
 p=argparse.ArgumentParser();p.add_argument('--rep',type=int,required=True); a=p.parse_args(); assert 0<=a.rep<3 and torch.cuda.device_count()==1
 source=_paths.code('zuco_word_scaling_v2.py'); expected=Path(__file__).with_name('scaling_source.sha256').read_text().strip(); assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
 spec=importlib.util.spec_from_file_location('legacy_scaling',source); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 prior=ROOT/'scaling_results/word_identity_learned_v2'; meta=json.loads((prior/'protocol.json').read_text()); old=list(csv.DictReader((prior/'results.csv').open())); assert {'prior_top1','real_top1','test_shuffled_top1'}<=set(old[0]); assert abs(np.mean([float(r['prior_top1']) for r in old])-.186)<=.015,'Historical frequency baseline not verified as 18.6%; inspect 11/25 protocol'
 seed=int(meta['seed']); epochs=int(meta['epochs']); assert int(meta['repeats'])>=3; rep=a.rep; oldmap={float(r['fraction']):r for r in old if int(r['repeat'])==rep+1}; assert len(oldmap)==4
 out=OUT/f'rep_{rep}';out.mkdir(parents=True,exist_ok=True)
 design={'legacy_source':expected,'legacy_protocol_hash':hashlib.sha256((prior/'protocol.json').read_bytes()).hexdigest(),'rep':rep,'seed':seed,'epochs':epochs,'batch_size':512,'fractions':list(m.FRACTIONS),'rho':[0,.001,.01],'embedding':'all-MiniLM-L6-v2 (local only), PCA train vocabulary only; lexical nuisance coefficients fit on first 10% train; test residual correlations reported','conditions':['legacy_pool_scaling','train_subset_scaling','injected','injected_then_shuffled'],'primary':'paired comparisons within train-subset normalization; legacy baseline comparison kept separate'}; design['wrapper_hash']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(); dp=out/'design.json'; assert not dp.exists() or json.loads(dp.read_text())==design;dp.write_text(json.dumps(design,indent=2));
 if (out/'COMPLETE').exists(): return
 Xs=[];ss=[];ws=[];ps=[];us=[]
 for path in sorted((ROOT/'frp').glob('SR_*.npz')):
  with np.load(path) as d:
   x=d['frp'].reshape(len(d['frp']),-1).astype('float32');s=d['sent'].astype(int);w=np.array([str(z).lower().strip() for z in d['word']],dtype=object);pos=d['widx'].astype(int);assert len(x)==len(s)==len(w)==len(pos);Xs.append(x);ss.append(s);ws.append(w);ps.append(pos);us.extend([path.stem]*len(x))
 X=np.concatenate(Xs);del Xs;sent=np.concatenate(ss);word=np.concatenate(ws);pos=np.concatenate(ps);subj=np.asarray(us);uniq=np.unique(sent);perm=np.random.default_rng(seed).permutation(uniq);nt=round(.2*len(uniq));test_sents=perm[:nt];pool=perm[nt:];test_mask=np.isin(sent,test_sents);trainmask=~test_mask; assert len(pool)==320 and nt==80
 order=np.random.default_rng(seed+1000+rep).permutation(pool); first=np.isin(sent,order[:32]); vocab_words=sorted(set(map(str,word[first&trainmask])));vocab={w:i for i,w in enumerate(vocab_words)}; avail=np.isin(word,vocab_words)
 groups=defaultdict(list)
 for i in np.flatnonzero(test_mask&avail): groups[int(sent[i])].append(int(i))
 groups={s:np.asarray(ix,int) for s,ix in groups.items() if len(set(map(str,word[ix])))>=3};it=np.concatenate(list(groups.values()));cand={s:np.array(sorted(set(vocab[str(word[i])] for i in ix)),int) for s,ix in groups.items()}; sh=m.matched_shuffle_indices(it,subj,sent,np.random.default_rng(seed+20000+rep)); ip={int(i):j for j,i in enumerate(it)};shpos=np.array([ip[int(i)] for i in sh]);
 # Shared across fractions: keys learned from first 10% only. No target EEG or evaluation labels fit a model.
 from sentence_transformers import SentenceTransformer
 from sklearn.decomposition import PCA
 enc=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu',local_files_only=True); emb=enc.encode(vocab_words,batch_size=128,show_progress_bar=False);Z=PCA(n_components=4,svd_solver='full').fit_transform(emb); del enc,emb
 freq=Counter(map(str,word[first&trainmask])); V=np.zeros((len(word),4)); base=np.column_stack([np.array([len(str(w)) for w in word]),np.log1p([freq[str(w)] for w in word]),pos]); keys=np.flatnonzero(avail);V[keys]=Z[[vocab[str(word[i])] for i in keys]]
 # Word-position lags -1,0,+1 within the exact subject/sentence; missing neighbors zero with availability indicator.
 lookup={(str(s),int(t),int(p)):i for i,(s,t,p) in enumerate(zip(subj,sent,pos))}; assert len(lookup)==len(word),'Duplicate fixation word rows; require verified mapping'; blocks=[]
 for lag in (-1,0,1):
  ix=np.array([lookup.get((str(s),int(t),int(p)+lag),-1) for s,t,p in zip(subj,sent,pos)]); valid=ix>=0; z=np.zeros((len(word),4));z[valid,:3]=base[ix[valid]];z[:,3]=valid;blocks.append(z)
 D=np.column_stack([np.ones(len(word)),*blocks]); fit=first&avail; B=np.linalg.lstsq(D[fit],V[fit],rcond=1e-10)[0];R=V-D@B; rel=lambda d,z:float(np.linalg.norm(d.T@z)/max(np.linalg.norm(d)*np.linalg.norm(z),1e-20)); assert rel(D[fit],R[fit])<1e-8; Q=np.random.default_rng(seed+70000+rep).normal(size=(4,X.shape[1])).astype('float32');
 def scaled(ids,eval_ids):
  out=np.empty((len(eval_ids),X.shape[1]),np.float32)
  for s in np.unique(subj):
   tr=ids[subj[ids]==s]; te=np.flatnonzero(subj[eval_ids]==s); assert len(tr); mu=X[tr].mean(0);sd=X[tr].std(0)+1e-5;out[te]=np.clip((X[eval_ids[te]]-mu)/sd,-10,10)
  return out
 def fit_predict(x,y,xt):
  torch.manual_seed(seed+rep);torch.cuda.manual_seed_all(seed+rep);net=nn.Sequential(nn.Linear(X.shape[1],256),nn.ReLU(),nn.Dropout(.25),nn.Linear(256,len(vocab))).cuda();opt=torch.optim.AdamW(net.parameters(),lr=5e-4,weight_decay=.01); loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=512,shuffle=True,generator=torch.Generator().manual_seed(seed+rep))
  for _ in range(epochs):
   net.train()
   for xx,yy in loader:opt.zero_grad(set_to_none=True);nn.functional.cross_entropy(net(xx.cuda()),yy.cuda()).backward();opt.step()
  net.eval();
  with torch.no_grad():return np.concatenate([net(torch.from_numpy(v).cuda()).cpu().numpy() for v in np.array_split(xt,max(1,int(np.ceil(len(xt)/1024))))])
 def score(pred,counts):return m.evaluate(pred,it,groups,cand,word,vocab,counts)
 rows=[];diag=[];legacy=[]
 for f in m.FRACTIONS:
  n=round(f*len(pool));ids=np.flatnonzero(trainmask&np.isin(sent,order[:n])&avail);y=np.array([vocab[str(w)] for w in word[ids]],np.int64);counts=np.bincount(y,minlength=len(vocab)); o=oldmap[f];assert all(int(o[k])==v for k,v in {'train_sentences':n,'train_instances':len(ids),'vocab_size':len(vocab),'test_queries':len(it),'test_sentences':len(groups)}.items())
  # Reproduce original pool normalizer and same classifier first.
  poolids=np.flatnonzero(trainmask); xp=scaled(poolids,ids);tp=scaled(poolids,it);sp=fit_predict(xp,y,tp); sm=score(sp,counts); legacy.append({'fraction':f,'prior_match':abs(sm['prior_top1']-float(o['prior_top1']))<1e-10,'real_top1_difference':sm['top1']-float(o['real_top1']),'test_shuffled_top1_difference':score(sp[shpos],counts)['top1']-float(o['test_shuffled_top1'])});del xp,tp,sp
  x=scaled(ids,ids);t=scaled(ids,it);pred=fit_predict(x,y,t);baseline=score(pred,counts);rows.append({'fraction':f,'condition':'real','rho':0,**baseline});rows.append({'fraction':f,'condition':'test_shuffled','rho':0,**score(pred[shpos],counts)})
  trsh=m.matched_shuffle_indices(ids,subj,sent,np.random.default_rng(seed+100000+rep*100+int(f*100)));im={int(i):j for j,i in enumerate(ids)};trpos=np.array([im[int(i)] for i in trsh]);rows.append({'fraction':f,'condition':'train_shuffled','rho':0,**score(fit_predict(x[trpos],y,t),counts)})
  # Fixed shared feature mixing, amplitude calibrated only from selected train samples.
  jr=(R[ids]@Q).astype('float32');jt=(R[it]@Q).astype('float32');vy=float(np.var(x,axis=0,dtype=np.float64).mean());vj=float(np.var(jr,axis=0,dtype=np.float64).mean());assert vy>0 and vj>0
  for rho in (.001,.01):
   amp=np.sqrt(rho/(1-rho)*vy/vj);xj=(x+amp*jr).astype('float32');tj=(t+amp*jt).astype('float32');pr=fit_predict(xj,y,tj);rows.append({'fraction':f,'condition':'injected','rho':rho,**score(pr,counts)});rows.append({'fraction':f,'condition':'injected_then_shuffled','rho':rho,**score(pr[shpos],counts)});diag.append({'fraction':f,'rho':rho,'train_component_ratio':float((amp**2*vj)/(vy+amp**2*vj)),'train_lexical_cross_norm':rel(D[ids],R[ids]),'test_lexical_cross_norm':rel(D[it],R[it]),'test_label_swap':float(np.mean(word[sh]!=word[it]))})
  del x,t,jr,jt,xj,tj
 (out/'legacy_reproduction.json').write_text(json.dumps(legacy,indent=2));(out/'injection_diagnostics.json').write_text(json.dumps(diag,indent=2));
 with (out/'results.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (out/'COMPLETE').write_text('complete; inspect historical reproduction before manuscript use\n')
if __name__=='__main__':main()
