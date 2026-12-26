"""Build explicitly labelled linguistic proxies from existing aligned forward words.
Canonical arrays, if supplied, take precedence. Reverse arrays are mirrored annotations,
NOT linguistic surprisal of reverse speech. No EEG used to generate features.
"""
import argparse, json, os
from pathlib import Path
import numpy as np
from audio import ROOT

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); a=p.parse_args(); out=Path(a.out)
    if all((out/d/f'run-{r:02d}.npz').exists() for d in ['fwd','rev'] for r in range(1,21)):
        print('Using existing linguistic arrays; verify provenance.json'); return
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    name=os.environ.get('ACL_LM','gpt2'); tok=AutoTokenizer.from_pretrained(name,use_fast=True); model=AutoModelForCausalLM.from_pretrained(name).eval().to('cuda:0')
    E=model.get_input_embeddings().weight.detach(); provenance={'type':'GPT2-derived proxy, not canonical Broderick 2018 semantic dissimilarity','model':name,'commit':getattr(model.config,'_commit_hash',None),'surprisal':'sum of negative log conditional token probabilities in bits, within run, 512 token left context','dissimilarity':'1 - cosine of mean input token embeddings of current word vs mean embeddings of preceding 20 words','reverse':'forward word values mirrored to original word offset, not true reversed-speech semantics','onset':'already included in acoustic 38 features'}
    for r in range(1,21):
        paths={d:out/d/f'run-{r:02d}.npz' for d in ['fwd','rev']}
        if all(v.exists() for v in paths.values()): continue
        with np.load(ROOT/'bro_feat_fwd'/f'stim_run-{r:02d}.npz') as f:
            words=[str(w).strip() for w in f['word']]; ons=f['w_on']; offs=f['w_off']; T=len(f['env'])
        assert len(words)==len(ons)==len(offs) and len(words)>0 and np.isfinite(ons).all() and np.max(offs)<=T/100+2
        ids=[]; spans=[]
        for i,w in enumerate(words):
            a=tok.encode((' ' if i else '')+w,add_special_tokens=False); spans.append((len(ids),len(ids)+len(a))); ids+=a
        ids=[tok.eos_token_id]+ids; nll=np.zeros(len(ids)); device=E.device
        with torch.inference_mode():
            for start in range(1,len(ids),256):
                end=min(start+256,len(ids)); left=max(0,start-512); x=torch.tensor(ids[left:end],device=device).unsqueeze(0); logits=model(x,use_cache=False).logits[0,start-left-1:end-left-1].float(); target=x[0,start-left:end-left]; nll[start:end]=(-torch.log_softmax(logits,dim=-1).gather(1,target[:,None]).squeeze(1)/np.log(2)).cpu().numpy()
            vecs=[]; vals=[]
            for l,h in spans:
                if h==l: vecs.append(None); vals.append([0.,0.]); continue
                v=E[torch.tensor(ids[l+1:h+1],device=device)].float().mean(0); hist=[x for x in vecs[-20:] if x is not None]; dis=float(1-torch.nn.functional.cosine_similarity(v[None],torch.stack(hist).mean(0)[None]).item()) if hist else 0.; vecs.append(v); vals.append([float(nll[l+1:h+1].sum()),dis])
        vals=np.asarray(vals,dtype='f'); vals-=vals.mean(0) # center word amplitudes so onset predictor absorbs mean
        for d,path in paths.items():
            if path.exists(): continue
            with np.load(ROOT/f'bro_feat_{d}'/f'stim_run-{r:02d}.npz') as f: n=len(f['env'])
            times=ons if d=='fwd' else T/100-offs; idx=np.rint(times*100).astype(int); Z=np.zeros((n,2),dtype='f'); valid=(idx>=0)&(idx<n); np.add.at(Z,idx[valid],vals[valid]); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp.npz'); np.savez_compressed(tmp,Z=Z); tmp.replace(path)
        print('linguistic proxy',r,flush=True)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
if __name__=='__main__': main()
