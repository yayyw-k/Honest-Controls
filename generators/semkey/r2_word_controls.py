"""Optional verified word-interval adapter for SemKey R2-B and ocular probe.
The model accepts continuous samples, not word vectors. Fit on aligned train word means;
subtract predicted word-level component on corresponding time intervals with averaging of
any overlapping corrections. This explicit operationalization is not the original FRP probe.
"""
import numpy as np

def prepare(cfg,white,rows,order,raw_tasks,eye,random_ch):
 from sklearn.model_selection import GroupKFold
 from sklearn.linear_model import LinearRegression
 from sklearn.metrics import r2_score
 from collections import defaultdict
 required=('train_words','test_words_by_position','interval_mapping_source')
 if not all(k in cfg for k in required):raise ValueError('Missing verified train/test word intervals and provenance')
 if not cfg['interval_mapping_source']:raise ValueError('Missing alignment provenance')
 def key(r,task):return '|'.join(map(str,[r['prompt'][1],task,r['prompt'][2]]))
 def words(x,mask,items):
  x=np.asarray(x);m=np.asarray(mask).astype(bool);assert x.ndim==2 and x.shape[1]==128 and m.shape==(len(x),)
  v=[];y=[];sp=[]
  for item in items:
   l,h=int(item['start']),int(item['stop']); assert 0<=l<h<=len(x) and m[l:h].all();e=np.array([item['TRT'],item['nFix']],float);assert np.isfinite(e).all() and np.all(e>=0);v.append(x[l:h,:104].mean(0));y.append(e);sp.append((l,h))
  assert v and np.isfinite(v).all();return np.asarray(v,float),np.asarray(y,float),sp
 train=defaultdict(list); tgroups=defaultdict(list); train_seen=set()
 for r in cfg['train_words']:
  i=int(r['white_row']);assert 0<=i<len(white) and i not in train_seen;train_seen.add(i);q=white.iloc[i];assert q['phase']=='train';assert all(str(q[k])==str(r[k]) for k in ('dataset','task','subject','text uid','input text'))
  k='|'.join(map(str,[q['dataset'],q['task'],q['subject']]));x,y,_=words(q['eeg'],q['mask'],r['words']);train[k].append(x);tgroups[k].append((x,y,[str(q['input text'])]*len(x)))
 test={int(k):v for k,v in cfg['test_words_by_position'].items()};assert set(test)==set(range(len(rows))), 'B requires verified intervals for all official inference rows'
 needed={key(r,raw_tasks[order[i]]) for i,r in enumerate(rows)};assert needed<=set(train) and needed<=set(eye) and needed<=set(random_ch)
 models={};probe=[]
 for k in sorted(needed):
  X=np.concatenate(train[k]);assert len(X)>104
  for tag,ch in [('ocular',eye[k]),('random',random_ch[k])]:
   rest=np.array([j for j in range(104) if j not in ch]);ch=np.array(ch,int);A=X[:,ch];B=X[:,rest];mu=A.mean(0);coef=np.linalg.lstsq(A-mu,B-B.mean(0),rcond=1e-10)[0];models[(k,tag)]=(ch,rest,mu,coef)
  # Within-subject, sentence-disjoint 5-fold probe, train-only normalization implicit in linear fit.
  X=np.concatenate([v[0] for v in tgroups[k]]);Y=np.concatenate([v[1] for v in tgroups[k]]);G=np.concatenate([v[2] for v in tgroups[k]]);assert len(set(G))>=5;pred=np.empty_like(Y)
  for tr,te in GroupKFold(5).split(X,groups=G):pred[te]=LinearRegression().fit(X[tr],Y[tr]).predict(X[te])
  probe.append({'key':k,'n_words':len(X),'n_sentences':len(set(G)),'TRT_R2':float(r2_score(Y[:,0],pred[:,0])),'nFix_R2':float(r2_score(Y[:,1],pred[:,1]))})
 def transform(i,tag):
  r=rows[i];item=test[i];assert str(item['text uid'])==str(r['text uid']) and str(item['target'])==str(r['target text']);x=r['eeg'].numpy();m=r['mask'].numpy();v,y,sp=words(x,m,item['words']);k=key(r,raw_tasks[order[i]]);ch,rest,mu,B=models[(k,tag)];pred=(v[:,ch]-mu)@B;corr=np.zeros((len(x),len(rest)),np.float32);cnt=np.zeros(len(x),np.float32)
  for (l,h),p in zip(sp,pred):corr[l:h]+=p.astype('float32');cnt[l:h]+=1
  z=x.copy();z[:,rest]-=corr/np.maximum(cnt[:,None],1);assert np.array_equal(z[:,104:],x[:,104:]);assert np.array_equal(z[~m.astype(bool)],x[~m.astype(bool)]);return z
 return transform,probe
