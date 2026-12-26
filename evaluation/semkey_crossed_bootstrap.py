import csv,sys,numpy as np,collections
d=sys.argv[1]
man={r['position']:r for r in csv.DictReader(open(d+'/manifest.csv')) if r['eligible']=='True'}
q=collections.defaultdict(dict)
for r in csv.DictReader(open(d+'/minilm_paired_queries.csv')): q[r['mode']][r['position']]=r
pos=sorted(man)
sent=np.array([man[p]['target'] for p in pos]); subj=np.array([man[p]['subject'] for p in pos])
us,si=np.unique(sent,return_inverse=True); uj,sj=np.unique(subj,return_inverse=True)
def arr(mode,key): return np.array([float(q[mode][p][key]) for p in pos])
rng=np.random.default_rng(0); B=5000
def boot(x):
    out=[]
    for _ in range(B):
        ws=rng.poisson(1,len(us)); wj=rng.poisson(1,len(uj))  # crossed Poisson bootstrap
        w=ws[si]*wj[sj]
        out.append((w*x).sum()/max(w.sum(),1))
    return np.quantile(out,[.025,.975])
for key in ['recipient_preference','10_way','cosine']:
    print('==',key)
    for m in ['real','direct_only','both','guidance_only','guidance_random','noise','zero']:
        x=arr(m,key); print(m, round(x.mean(),4), np.round(boot(x),4))
    for a,b in [('real','direct_only'),('real','both'),('real','guidance_only'),('real','guidance_random'),('real','noise')]:
        x=arr(a,key)-arr(b,key); print(a,'-',b, round(x.mean(),4), np.round(boot(x),4))
pc={r['position']:r for r in csv.DictReader(open(d+'/paired_cosines.csv'))}
print('primary-scorer cosine diffs')
for b in ['direct_only','guidance_only','noise']:
    x=np.array([float(pc[p]['real'])-float(pc[p][b]) for p in pos]); print('real -',b, round(x.mean(),4), np.round(boot(x),4))
