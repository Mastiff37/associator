"""Train a raw row encoder by predicting held-out measurements from other reports.

Known simulator memberships select positive and counterfactual support only in
training. The predictor never sees hidden X, sensor IDs or the held-out z.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from core import ReportEncoder,pack
from simulator import generate

class MaskedOperator(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.embed=ReportEncoder(width=width)
        self.query=nn.Sequential(nn.Linear(4,width),nn.GELU(),nn.Linear(width,width))
        self.q=nn.Linear(width,width)
        self.k=nn.Linear(width,width)
        self.v=nn.Linear(width,width)
        self.time=nn.Sequential(nn.Linear(7,24),nn.GELU(),nn.Linear(24,4))
        self.head=nn.Sequential(nn.Linear(2*width,2*width),nn.GELU(),nn.Linear(2*width,1))
        self.register_buffer('scales',torch.exp(torch.linspace(np.log(.035),np.log(95),7)).float())
        self.width=width
    def forward(self,t,h,idx,ctx,seen,zj,membership=None):
        # Query rows contain J only. Keys receive the intact support tuples.
        op=zj[idx,:,1:]
        m,r,d=op.shape
        q=self.query(op)
        qk=self.q(q).reshape(m,r,4,-1).transpose(1,2)
        key=self.k(h)[ctx].reshape(m,ctx.shape[1],4,-1).transpose(1,2)
        val=self.v(h)[ctx].reshape(m,ctx.shape[1],4,-1).transpose(1,2)
        dt=t[idx,None]-t[ctx]
        timed=self.time(torch.tanh(dt[...,None]/self.scales)).transpose(1,2)
        energy=(qk@key.transpose(-1,-2))/(self.width//4)**.5+timed[:,:,None]
        if membership is not None:
            # Optional differentiable support from learned track slots.
            # This does not supply true memberships at inference.
            energy=energy+membership.clamp_min(1e-8).log()[:,None,None,:]
        a=energy.masked_fill(~seen[:,None,None,:],-1e4).softmax(-1)
        v=(a@val).transpose(1,2).reshape(m,r,-1)
        return self.head(torch.cat([q,v],dim=-1)).squeeze(-1)

def sample(t,y,zj,valid,rng,cross_only=False,matched_time=False):
    # An episode requests a report from one true fragment and compares to
    # support from a neighboring alternative fragment, not random easy clutter.
    fg=np.unique(y[y>=0])
    members={k:np.flatnonzero(y==k) for k in fg}
    out=[];a=[];b=[]
    stamps=t.numpy()
    pattern=zj[...,1:].numpy() if cross_only else None
    for k in fg:
        q=members[k]
        if len(q)<5:continue
        for i in rng.choice(q,min(14,len(q)//2),replace=False):
            near=fg[fg!=k]
            if not len(near):continue
            counts=np.array([(np.abs(np.asarray(t[members[x]])-float(t[i]))<12).sum() for x in near])
            k2=rng.choice(near,p=(counts+1)/(counts+1).sum())
            pos=q[q!=i]
            neg=members[k2]
            if cross_only:
                keep=np.any(pattern!=pattern[i],axis=(1,2))
                pos=pos[keep[pos]];neg=neg[keep[neg]]
            count=min(55,len(pos),len(neg))
            if count<4:continue
            if matched_time:
                from scipy.optimize import linear_sum_assignment
                pos=pos[np.abs(stamps[pos]-stamps[i])<=20]
                neg=neg[np.abs(stamps[neg]-stamps[i])<=20]
                if min(len(pos),len(neg))<4:continue
                diff=np.abs(stamps[pos,None]-stamps[None,neg])
                u,v=linear_sum_assignment(diff)
                keep=np.flatnonzero(diff[u,v]<=1.8)
                if len(keep)<4:continue
                ii=rng.choice(keep,min(55,len(keep)),replace=False)
                a.append(pos[u[ii]]);b.append(neg[v[ii]])
            else:
                a.append(rng.choice(pos,count,replace=False))
                b.append(rng.choice(neg,count,replace=False))
            out.append(i)
    if not len(out):return
    d=np.zeros((len(out)*2,55),int);mask=np.zeros_like(d,bool)
    for j,c in enumerate(a+b):
        d[j,:len(c)]=c
        mask[j,:len(c)]=True
    idx=torch.as_tensor(out)
    return idx,torch.from_numpy(d),torch.from_numpy(mask)

def evaluate_batch(model,b,y,rng,cross_only=False,matched_time=False):
    t,raw,valid=pack(b)
    e=sample(t,y,raw,valid,rng,cross_only,matched_time)
    if e is None:return
    idx,ctx,seen=e
    h=model.embed(t,raw,valid)
    pr,neg=model(t,h,idx.repeat(2),ctx,seen,raw).chunk(2)
    # Score correct-support and wrong-support contexts on exactly the same
    # raw query; training is independent of any state estimate or KF.
    gt=raw[idx,:,0]; ok=valid[idx]
    er=F.smooth_l1_loss(pr,gt,reduction='none',beta=.14)
    en=F.smooth_l1_loss(neg,gt,reduction='none',beta=.14)
    ep=(er*ok).sum(1)/ok.sum(1)
    eq=(en*ok).sum(1)/ok.sum(1)
    return ep,eq,(pr-gt).abs()[ok],(neg-gt).abs()[ok],gt.abs()[ok]

def train(initial,out,steps):
    torch.manual_seed(141921)
    rng=np.random.default_rng(38423)
    m=MaskedOperator()
    p=torch.load(initial,map_location='cpu',weights_only=True)['model']
    m.embed.load_state_dict({k[6:]:v for k,v in p.items() if k.startswith('embed.')})
    opt=torch.optim.AdamW(m.parameters(),lr=.00075)
    tic=time.monotonic();ls=[]
    for i in range(steps):
        b,y,*_=generate(388000+i,int(rng.integers(225,550)),
                motion='map_free' if i%2 else 'road',noise=rng.uniform(.007,.020),
                heterogeneous=i%4==0,structured=i%3!=0)
        v=evaluate_batch(m,b,y,rng)
        if v is None:continue
        a,n,*_=v
        loss=a.mean()+.35*F.softplus(10*(a-n+.075)).mean()/10
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
        ls.append([float(a.detach().mean()),float(n.detach().mean()),float((a<n).float().mean())])
        if (i+1)%100==0 or i+1==steps:
            print(i+1,np.mean(ls,axis=0).round(4),round(time.monotonic()-tic,1),flush=True);ls=[]
            tmp=out.with_suffix('.tmp');torch.save(dict(model=m.state_dict(),scenes=i+1),tmp);tmp.replace(out)

def test(weight,dest,cross_only=False,matched_time=False):
    m=MaskedOperator().eval();m.load_state_dict(torch.load(weight,weights_only=True)['model'])
    result=[]
    for family in ('road','map_free'):
        for i in range(10):
            seed=390000+i
            b,y,*_=generate(seed,550,motion=family,heterogeneous=i%2==0,structured=True)
            with torch.inference_mode():
                stats=evaluate_batch(m,b,y,np.random.default_rng(seed),cross_only=cross_only,matched_time=matched_time)
                if stats is None:continue
                a,n,x,z,base=stats
            r=dict(seed=seed,family=family,correct_mae=float(x.mean()),wrong_mae=float(z.mean()),
                   zero_mae=float(base.mean()),chose_correct=float((a<n).float().mean()),queries=len(a))
            result.append(r)
    dest.write_text(json.dumps(result,indent=2)+'\n')
    for f in ('road','map_free'):
        print(f,np.mean([[r[k] for k in ('correct_mae','wrong_mae','zero_mae','chose_correct')] for r in result if r['family']==f],0))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('initial',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--steps',type=int,default=1000);p.add_argument('--cross-only',action='store_true');p.add_argument('--matched-time',action='store_true')
    a=p.parse_args();torch.set_num_threads(2)
    if a.steps:train(a.initial,a.out,a.steps)
    suffix=('.cross' if a.cross_only else '')+('.matched' if a.matched_time else '')
    test(a.out,a.out.with_suffix(suffix+'.json'),a.cross_only,a.matched_time)
