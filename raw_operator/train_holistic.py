"""Whole-batch length curriculum and optional training-only masked reports."""
import argparse,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from core import pack
from relation import RelationPartition
from simulator import generate
from masked_operator import MaskedOperator
from run import loss

def training_inputs(seed,i,rng):
    # Both variants see the same fresh scenes and batch-size extremes.
    if i%13==12:n=10000
    elif i%5==4:n=int(rng.integers(2200,5100))
    else:n=int(rng.integers(380,1300))
    return generate(seed+i,n,motion=('road' if i%2==0 else 'map_free'),noise=rng.uniform(.009,.024),
                    heterogeneous=i%4==2,structured=i%3!=0,moving=(i//2)%2==1)

def soft_masked(model,head,inp,rng):
    # Separate auxiliary view: query values are removed before computing all
    # memberships; no support value for the withheld row survives this pass.
    t,v,valid=inp
    n=len(t)
    pick=np.sort(rng.choice(n,min(72,n//6),replace=False))
    idx=torch.from_numpy(pick)
    masked=v.clone();masked[idx,:,0]=0
    hidden=model(* (t,masked,valid)).softmax(-1)[:,:-1]
    w=head.embed(t,masked,valid)
    # Compute budget: combine temporally local candidates and a uniform global
    # sample, all bidirectional. Support assignment weights are learned jointly.
    order=t.argsort();rank=order.argsort()
    close=rank[idx,None]+torch.arange(-38,39)[None]
    bounds=(close>=0)&(close<n)
    nearby=order[close.clamp(0,n-1)]
    farther=torch.from_numpy(rng.choice(n,min(n,44),replace=False)).expand(len(idx),-1)
    ctx=torch.cat((nearby,farther),1)
    visible=torch.ones(n,dtype=torch.bool);visible[idx]=False
    seen=visible[ctx];seen[:,:nearby.shape[1]]&=bounds
    seen[:,nearby.shape[1]:]&=~(farther[:,:,None]==nearby[:,None,:]).any(-1)
    mem=hidden[idx]
    # Soft expectation over all slots; no predicted IDs, KF or hard assignment
    # enter the auxiliary task. Use the three highest weight terms of the
    # training-only expectation to limit memory, never at inference.
    p,seats=mem.topk(k=min(3,mem.shape[1]),dim=1)
    m=p.shape[1]
    prior=hidden[ctx].gather(2,seats[:,None,:].expand(-1,ctx.shape[1],-1)).transpose(1,2)
    pr=head(t,w,idx.repeat_interleave(m),ctx.repeat_interleave(m,0),seen.repeat_interleave(m,0),masked,
            membership=prior.reshape(-1,ctx.shape[1])).reshape(len(idx),m,-1)
    err=F.smooth_l1_loss(pr,v[idx,None,:,0].expand_as(pr),reduction='none',beta=.16)
    mask=valid[idx,None]
    err=(err*mask).sum(-1)/mask.sum(-1)
    pp=p/p.sum(1,keepdim=True).clamp_min(1e-8)
    return (pp*err).sum(1).mean()

def difficult_pairs(logits,y,t,rng):
    """Train direct scene membership against near-time distractors and long positives."""
    n=len(y)
    order=t.argsort().numpy()
    a=rng.integers(0,n,min(2400,3*n))
    b=a+rng.integers(-90,91,len(a))
    good=(b>=0)&(b<n)&(a!=b)
    a,b=order[a[good]],order[b[good]]
    negative=(y[a]!=y[b])&(y[a]>=0)
    a,b=a[negative],b[negative]
    xa,xb=[],[]
    for k in np.unique(y[y>=0]):
        g=np.flatnonzero(y==k)
        if len(g)<2:continue
        # Sample points from anywhere on the fragment, even across tiles.
        h=rng.choice(g,(min(len(g),45),2),replace=True)
        h=h[h[:,0]!=h[:,1]]
        xa.extend(h[:,0]);xb.extend(h[:,1])
    p=logits.softmax(-1)[:,:-1]
    penalty=logits.new_zeros(())
    if len(xa):
        same=(p[xa]*p[xb]).sum(-1)
        penalty=penalty-.65*same.clamp_min(1e-6).log().mean()
    if len(a):
        diff=(p[a]*p[b]).sum(-1).clamp(max=1.-1e-6)
        penalty=penalty-torch.log1p(-diff).mean()
    return penalty

def train(seed,steps,mode,initial,dst,aux_init):
    torch.manual_seed(612104)
    rng=np.random.default_rng(seed+573)
    pair=np.random.default_rng(seed+811)
    augment=np.random.default_rng(seed+989)
    arng=np.random.default_rng(seed+1931)
    model=RelationPartition()
    original=torch.load(initial,weights_only=True)
    model.load_state_dict(original['model'])
    if mode=='masked':
        head=MaskedOperator().eval()
        head.load_state_dict(torch.load(aux_init,weights_only=True)['model'])
        head.requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=.00026)
    t0=time.monotonic();stats=[]
    for i in range(steps):
        b,y,*_=training_inputs(seed,i,rng)
        inp=pack(b)
        raw=inp
        if i%4!=2:
            t,v,mask=inp
            signs=torch.from_numpy(augment.choice([-1.,1.],size=v.shape[:2]).astype(np.float32))
            inp=t,v*signs[...,None],mask
        opt.zero_grad(set_to_none=True)
        p=model(*inp)
        value=loss(p,y,pair)
        a=value.new_zeros(())
        # Masked prediction is strictly auxiliary; skip its additional pass on
        # the longest batches to keep full-scene supervised training tractable.
        if mode=='masked' and i%3==0 and len(y)<=2500:a=soft_masked(model,head,raw,arng)
        if mode=='purity':a=difficult_pairs(p,y,inp[0],arng)
        (value+(.38 if mode=='purity' else .20)*a).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        stats.append([float(value.detach()),float(a.detach()),len(y)])
        if i%40==39 or i+1==steps:
            print(i+1,np.mean(stats,axis=0).round(4),round(time.monotonic()-t0,1),flush=True)
            stats=[]
            tmp=dst.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(),variant='supervised_signed',scenes=i+1,
                            complete=i+1==steps,study=mode),tmp)
            tmp.replace(dst)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['masked','length','purity'])
    p.add_argument('output',type=Path)
    p.add_argument('--initial',type=Path,default=Path('raw_operator/rg_supervised_signed.pt'))
    p.add_argument('--aux',type=Path,default=Path('raw_operator/masked_operator.pt'))
    p.add_argument('--steps',type=int,default=400)
    p.add_argument('--seed',type=int,default=403000)
    a=p.parse_args();torch.set_num_threads(2)
    train(a.seed,a.steps,a.mode,a.initial,a.output,a.aux)
