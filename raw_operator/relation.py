"""Joint learned local relations and global slot assignments on raw reports."""
import argparse, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from core import RawPartition,pack
from run import loss
from simulator import generate

class RelationLayer(nn.Module):
    def __init__(self,width=64,heads=4,multiscale=False):
        super().__init__()
        self.d=width//heads
        self.heads=heads
        self.qkv=nn.Linear(width,width*3)
        self.multiscale=multiscale
        if self.multiscale:
            self.register_buffer('time_scales',torch.exp(torch.linspace(math.log(.02),math.log(120),8)))
        self.time=nn.Sequential(nn.Linear(9 if multiscale else 1,24),nn.GELU(),nn.Linear(24,heads))
        self.send=nn.Linear(width,width)
        self.norm1=nn.LayerNorm(width)
        self.norm2=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
    def forward(self,t,h):
        # Overlapping compute tiles only; each report predicts exactly once.
        n,w=h.shape
        q,k,v=self.qkv(h).reshape(n,3,self.heads,self.d).permute(1,2,0,3)
        centers=torch.arange(0,n,48,device=t.device)
        src=centers[:,None]+torch.arange(-48,96,device=t.device)[None]
        dst=centers[:,None]+torch.arange(48,device=t.device)[None]
        ss=src.clamp(0,n-1);dd=dst.clamp(0,n-1)
        dt=t[dd][...,None]-t[ss][:,None,:]
        d=(dt.sign()*dt.abs().log1p()/4)[...,None]
        if self.multiscale:d=torch.cat([d,torch.tanh(dt[...,None]/self.time_scales)],dim=-1)
        bias=self.time(d).permute(0,3,1,2)
        keys=k[:,ss].permute(1,0,2,3)
        values=v[:,ss].permute(1,0,2,3)
        query=q[:,dd].permute(1,0,2,3)
        energy=(query @ keys.transpose(-1,-2))/math.sqrt(self.d)+bias
        attn=energy.masked_fill(((src<0)|(src>=n))[:,None,None,:],-1e4).softmax(-1)
        delta=(attn@values).transpose(1,2).reshape(-1,w)[:n]
        u=self.norm1(h+self.send(delta))
        return self.norm2(u+self.ff(u))

class RelationPartition(RawPartition):
    def __init__(self,state_dim=4,width=64,multiscale=False):
        super().__init__(state_dim,width)
        self.relate=nn.ModuleList([RelationLayer(width,multiscale=multiscale) for _ in range(2)])
        self.metric=nn.Linear(width,width)
        self.gate=nn.Parameter(torch.tensor(-1.5))
    def encode(self,t,zj,valid):
        first=self.embed(t,zj,valid)
        if not len(t):return first,first
        order=t.argsort(stable=True)
        if bool((t[order][1:]==t[order][:-1]).any()):
            order=torch.as_tensor(np.lexsort((*first.detach().cpu().numpy().T,t.detach().cpu().numpy())),device=t.device)
        h=first[order]
        ts=t[order]
        for layer in self.relate:h=layer(ts,h)
        context=h[order.argsort()]
        return first+self.gate.sigmoid()*context,context
    def forward_train(self,t,zj,valid):
        h,c=self.encode(t,zj,valid)
        return self.partition(t,h),self.metric(c)
    def forward(self,t,zj,valid):
        if not len(t):return torch.empty((0,1),device=t.device)
        return self.partition(t,self.encode(t,zj,valid)[0])

def relation_loss(e,y,t):
    # All valid nearby examples compete, including different vehicles at the
    # same time. Membership is simulator supervision, never an inference input.
    n=len(y);order=t.argsort()
    # Use time-rank to gather a manageable training candidate set.
    rad=40
    pos=torch.arange(n)[:,None]+torch.arange(-rad,rad+1)[None]
    valid=(pos>=0)&(pos<n)
    j=order[pos.clamp(0,n-1)]
    q=torch.as_tensor(y)[order]
    targets=torch.as_tensor(y)[j]
    good=(q[:,None]>=0)&(q[:,None]==targets)&valid&(order[:,None]!=j)
    bad=(q[:,None]!=targets)&valid
    normalized=F.normalize(e,dim=1)
    sim=(normalized[order,None]*normalized[j]).sum(-1)
    lp=F.softplus(-9*(sim-.45))
    ln=F.softplus(9*(sim-.45))
    # Downweight long temporal horizons until the local embeddings work.
    gp=(t[order,None]-t[j]).abs()
    decay=1/(1+gp/34)
    return (lp*good*decay).sum()/(good*decay).sum().clamp_min(1)+(ln*bad*decay).sum()/(bad*decay).sum().clamp_min(1)

def launch(start,dest,variant,steps,encoder=None):
    torch.manual_seed(627423)
    rng=np.random.default_rng(69359)
    sampling=np.random.default_rng(19373)
    augment=np.random.default_rng(23763)
    ck=torch.load(start,weights_only=True,map_location='cpu')
    relation=variant!='control'
    m=RelationPartition(multiscale=variant.endswith('multi')) if relation else RawPartition()
    m.load_state_dict(ck['model'],strict=not relation)
    if encoder is not None:
        before=torch.load(encoder,map_location='cpu',weights_only=True)
        m.embed.load_state_dict({k[6:]:v for k,v in before['model'].items() if k.startswith('embed.')})
    opt=torch.optim.AdamW(m.parameters(),lr=.00050)
    now=time.monotonic()
    series=[]
    for ii in range(steps):
        j=ii+1
        # Early: fewer simultaneous identities in ordinary fresh scenes.
        # Later: all tracks, interpolating multiple durations.
        if j<=220:n=int(rng.integers(160,340))
        elif j%17==0:n=int(rng.integers(1300,2200))
        elif j%7==0:n=int(rng.integers(580,1050))
        else:n=int(rng.integers(245,550))
        b,y,src,*_=generate(381000+ii,n,motion='road' if ii%2==0 else 'map_free',
                           noise=rng.uniform(.006,.020),heterogeneous=j>150 and ii%4==0,structured=j>140 and ii%3!=0)
        if j<=220:
            u=np.unique(src[src>=0]); k=2 if j<=100 else 4
            sub=rng.choice(u,min(k,len(u)),replace=False)
            select=np.isin(src,sub)|((src<0)&(rng.random(len(src))<(.2 if j<=100 else .55)))
            b=[b[i] for i in np.flatnonzero(select)];y=y[select]
        inp=pack(b)
        if variant=='supervised_signed' and (j%4!=0):
            t,val,mask=inp
            # Multiplying both sides of each scalar equation by -1 is
            # label-preserving. Augment only in training (no canonicalizer).
            sign=torch.from_numpy(augment.choice([-1.,1.],size=val.shape[:2]).astype(np.float32))
            inp=(t,val*sign[...,None],mask)
        opt.zero_grad(set_to_none=True)
        if relation:
            p,e=m.forward_train(*inp)
            a=relation_loss(e,y,inp[0]) if variant.startswith('supervised') else p.new_zeros(())
        else:
            p=m(*inp);a=p.new_zeros(())
        v=loss(p,y,sampling)
        (v+(.7 if j<=220 else .42)*a).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
        series.append([float(v.detach()),float(a.detach())])
        if j%50==0 or j==steps:
            print(j,np.mean(series,axis=0).round(4),round(time.monotonic()-now,1),flush=True)
            series=[]
            tmp=dest.with_suffix('.tmp')
            torch.save(dict(model=m.state_dict(),variant=variant,scenes=j,complete=j==steps),tmp)
            tmp.replace(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('variant',choices=['control','unsupervised','supervised','supervised_signed','supervised_multi'])
    p.add_argument('start',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--steps',type=int,default=1000);p.add_argument('--encoder',type=Path)
    a=p.parse_args();torch.set_num_threads(2)
    launch(a.start,a.dest,a.variant,a.steps,a.encoder)
