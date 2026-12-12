"""Unknown-count toy gate: one shared learned cell, default all-clutter seed."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from core import Report, ReportEncoder, pack, decode
from easy_consensus import atomic

DIR=Path(__file__).parent


def variable_scene(seed,count=None):
    rng=np.random.default_rng(seed)
    n=int(rng.integers(0,4)) if count is None else count
    origin=rng.uniform(-.45,.45,2)
    a=rng.uniform(-np.pi,np.pi)
    long=np.array([np.cos(a),np.sin(a)])
    side=long[::-1]*[-1,1]
    lanes=np.arange(n)-(n-1)/2
    sep=rng.uniform(.72,1.13)
    rng.shuffle(lanes)
    v=rng.uniform(.007,.018,n)
    wobble=rng.uniform(-.072,.072,n)
    ph=rng.uniform(-.6,.6,n)
    def truth(t):
        q=np.atleast_1d(t)[:,None]-25
        return (origin + (q*v+.027*np.sin(q*.1+ph))[:,:,None]*long
                +(sep*lanes+wobble*np.sin(q*.08+ph))[:,:,None]*side)
    num=rng.integers(3,6)
    ang=rng.uniform(0,np.pi)+np.arange(num)*np.pi/num+rng.uniform(-.18,.18,num)
    jac=np.column_stack((np.cos(ang),np.sin(ang),np.zeros((num,2))))
    # Number of reports has overlapping support across all hidden counts;
    # report count is not a deterministic cue to the ground-truth count.
    total=int(rng.integers(60,116))
    cl=total if n==0 else int(rng.integers(3,13))
    def times(k):return rng.uniform(0,50,k)
    a=[]
    for src in range(n):
        size=(total-cl)//n + int(src<(total-cl)%n)
        t=times(size); view=rng.integers(num,size=size)
        J=jac[view]
        z=np.einsum('ij,ij->i',truth(t)[:,src],J[:,:2])+rng.normal(0,.004,size)
        a.extend((ti,zi,ri,src) for ti,zi,ri in zip(t,z,J))
    for ti,ri in zip(times(cl),jac[rng.integers(num,size=cl)]):
        a.append((ti,rng.uniform(-1.75,1.75),ri,-1))
    rng.shuffle(a)
    b=[];y=[]
    for ti,zi,J,label in a:
        sign=rng.choice([-1,1])
        b.append(Report(float(ti),np.array([zi*sign]),J[None]*sign))
        y.append(label)
    return b,np.asarray(y),truth


class Iterate(nn.Module):
    def __init__(self,width=48,capacity=8):
        super().__init__()
        self.capacity=capacity
        self.embed=ReportEncoder(4,width)
        enc=nn.TransformerEncoderLayer(width,4,2*width,0.,batch_first=True,norm_first=True)
        self.context=nn.TransformerEncoder(enc,2,enable_nested_tensor=False)
        self.slots=nn.Parameter(torch.randn(capacity,width)*.3)
        # Birth reads do not depend on existing assignments, so all clutter
        # never prevents an empty slot from observing the scene.
        self.birth=nn.MultiheadAttention(width,4,batch_first=True)
        self.interact=nn.MultiheadAttention(width,4,batch_first=True)
        self.slot_step=nn.GRUCell(2*width+1,width)
        self.norm=nn.LayerNorm(width)
        self.key=nn.Linear(width,width)
        self.query=nn.Linear(width,width)
        self.present=nn.Linear(width,1)
        self.clutter=nn.Linear(width,1)
        self.keep=nn.Parameter(torch.tensor(.7))

    def forward(self,t,zj,valid,initial=None,passes=4,fit_adjust=None):
        h=(self.embed(t,zj,valid)+self.embed(t,-zj,valid))*.5
        h=self.context(h[None])[0]
        k=self.capacity
        if initial is None:
            initial=torch.full_like(t,k,dtype=torch.long)
        p=F.one_hot(initial,k+1).to(h.dtype)
        q=self.slots
        ret=[]
        for i in range(passes):
            w=p[:,:k]
            mass=w.sum(0)
            context=(w.T@h)/mass.clamp_min(1.)[:,None]
            birth=self.birth(q[None],h[None],h[None],need_weights=False)[0][0]
            q=self.slot_step(torch.cat((birth,context,torch.log1p(mass)[:,None]),1),q)
            delta=self.interact(q[None],q[None],q[None],need_weights=False)[0][0]
            q=self.norm(q+delta)
            occ=self.present(q).squeeze(-1)
            scores=(self.key(h) @ self.query(q).T)/h.size(1)**.5+occ[None]*.6
            logits=torch.cat((scores,self.clutter(h)),1)+self.keep*p
            if fit_adjust is not None:
                logits=fit_adjust(logits,p.argmax(1))
            ret.append((logits,occ))
            # The next pass sees the network's own evolving memberships.
            p=logits.softmax(1)
        return ret


def target_loss(p,o,y):
    k=len(o)
    live=np.unique(y[y>=0])
    target=np.full(len(y),k,np.int64)
    occupied=torch.zeros_like(o)
    if len(live):
        with torch.no_grad():
            log=p.log_softmax(1).cpu().numpy()
            cost=np.stack([log[y==j,:k].mean(0) for j in live])
            i,j=linear_sum_assignment(-cost)
        for m,g in zip(i,j):
            target[y==live[m]]=g
        occupied[j]=1.
    assign=F.cross_entropy(p,torch.from_numpy(target))
    return assign+.35*F.binary_cross_entropy_with_logits(o,occupied)


def make_hint(y,t,k,seed,stage):
    r=np.random.default_rng(seed)
    live=np.unique(y[y>=0]); ids=r.permutation(k)[:len(live)]
    p=np.full(len(y),k,dtype=np.int64)
    for src,lbl in zip(live,ids):
        p[y==src]=lbl
    if stage==0:
        pick=r.choice(len(y),int(r.integers(0,5)),replace=False)
        p[pick]=r.integers(k+1,size=len(pick))
    else:
        which=r.integers(4)
        order=np.argsort(t)
        size=max(1,len(y)//4)
        at=r.integers(len(y)-size)
        take=order[at:at+size]
        if which==0:p[take]=k
        else:
            if which==1 and len(ids)>1:p[p==ids[0]]=ids[1]
            elif which==2 and len(ids):p[take[p[take]==ids[0]]]=r.permutation(k)[0]
            elif len(ids)>1:
                old=p[take].copy()
                for x,z in zip(ids,np.roll(ids,1)):
                    p[take[old==x]]=z
            else:p[take]=r.integers(k+1,size=len(take))
    return torch.from_numpy(p)


def tally(y,p):
    u=np.unique(y[y>=0]); v=np.unique(p[p>=0])
    match=int(((p<0)&(y<0)).sum())
    if len(u) and len(v):
        m=np.array([[( (y==a)&(p==b) ).sum() for b in v] for a in u])
        a,b=linear_sum_assignment(-m)
        match+=int(m[a,b].sum())
    return len(y)-match,len(v)


@torch.inference_mode()
def validate(m,base):
    m.eval()
    rows=[]
    for n in range(4):
        for seed in range(base+n*100,base+n*100+8):
            b,y,_=variable_scene(seed,n)
            ret=m(*pack(b))
            a=[tally(y,decode(l).numpy()) for l,_ in ret]
            rows.append(dict(seed=seed,count=n,n=len(y),errors=[z[0] for z in a],counts=[z[1] for z in a]))
    all_wrong=[sum(r['errors'][i] for r in rows) for i in range(4)]
    count_good=[sum(r['counts'][i]==r['count'] for r in rows) for i in range(4)]
    summary=dict(errors=all_wrong,counts_correct=count_good,n=sum(r['n'] for r in rows),
                 exact=sum(r['errors'][-1]==0 for r in rows),scenes=len(rows))
    return summary,rows


def run(out,steps):
    torch.set_num_threads(3)
    torch.manual_seed(691)
    m=Iterate()
    opt=torch.optim.AdamW(m.parameters(),lr=.0008)
    resume=out/'resume.pt'; first=0; best=float('inf')
    if resume.exists():
        x=torch.load(resume,weights_only=True)
        m.load_state_dict(x['model']);opt.load_state_dict(x['optim']);first=x['step'];best=x['best']
    for i in range(first+1,steps+1):
        m.train()
        b,y,_=variable_scene(480000+i)
        raw=pack(b)
        # First learn sparse repairs, then structured corruptions. The final
        # stage mostly begins all clutter; later passes train on real rollouts.
        seed=499000+i
        if i<=200:hint=make_hint(y,raw[0],m.capacity,seed,0)
        elif i<=450 and i%3!=0:hint=make_hint(y,raw[0],m.capacity,seed,1)
        elif i>450 and i%5==1:hint=make_hint(y,raw[0],m.capacity,seed,1)
        else:hint=None
        ret=m(*raw,initial=hint)
        losses=[target_loss(p,o,y) for p,o in ret]
        loss=sum(l*w for l,w in zip(losses,(.12,.18,.26,.44)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
        opt.step()
        if i%150==0 or i==steps:
            score,_=validate(m,476000)
            print(i,score,flush=True)
            e=score['errors'][-1]
            if e<best:
                best=e
                atomic(dict(model=m.state_dict(),step=i),out/'best.pt')
            atomic(dict(model=m.state_dict(),optim=opt.state_dict(),step=i,best=best),resume)
    ck=torch.load(out/'best.pt',weights_only=True)
    m.load_state_dict(ck['model'])
    s,samples=validate(m,477000)
    print('test',ck['step'],s,flush=True)
    (out/'test.json').write_text(json.dumps(dict(summary=s,cases=samples),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default=DIR/'unknown_first',type=Path)
    p.add_argument('--steps',default=1500,type=int)
    x=p.parse_args();x.out.mkdir(parents=True,exist_ok=True);run(x.out,x.steps)
