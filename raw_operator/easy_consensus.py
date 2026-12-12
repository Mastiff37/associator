"""Whole-set learned consensus for the known-two, separated-vehicle gate."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from core import ReportEncoder, pack
from easy_repair import scene
from kalman import apply

DIR=Path(__file__).parent
VAL=range(465100,465132)
TEST=range(466000,466064)
PLOT=(466000,466001,466002,466003)


def sym(x):
    return .5*(x+x.transpose(0,1))


class Consensus(nn.Module):
    """Every report proposes a partition; the full set votes on proposals."""
    def __init__(self,width=40):
        super().__init__()
        self.encoder=ReportEncoder(4,width)
        layer=nn.TransformerEncoderLayer(width,4,2*width,dropout=0.,batch_first=True,norm_first=True)
        self.context=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.left=nn.Linear(width,24)
        self.right=nn.Linear(width,24)
        self.edge=nn.Sequential(nn.Linear(24,32),nn.GELU(),nn.Linear(32,7))
        self.vote=nn.Sequential(nn.Linear(9,32),nn.GELU(),nn.Linear(32,1))
        self.quality=nn.Sequential(nn.Linear(10,24),nn.GELU(),nn.Linear(24,1))
        self.log_scale=nn.Parameter(torch.tensor(1.8))

    def forward(self,t,zj,valid):
        h=.5*(self.encoder(t,zj,valid)+self.encoder(t,-zj,valid))
        h=self.context(h[None])[0]
        f=sym(self.edge(self.left(h)[:,None]*self.right(h)[None]))
        base=f[...,0]
        v=base
        for _ in range(3):
            q=v.tanh()
            avg=q @ q / len(q)
            v=base+sym(self.vote(torch.cat((f,v[...,None],avg[...,None]),-1)).squeeze(-1))
        q=v.tanh()
        # Read out a single coherent two-way partition. Candidate signs are
        # aligned by learned affinity; the relative sign names have no meaning.
        prop=(q.T @ q)/len(q)
        coh=(q*(base.tanh() @ q)).mean(0)/len(q)
        feat=torch.cat((f.mean(0),coh[:,None],q.abs().mean(0)[:,None],q.mean(0).abs()[:,None]),1)
        quality=self.quality(feat).squeeze(-1)
        # A learned ordering of the proposals removes sign cancellation.
        tie=quality.float().softmax(0)
        center=(q * ((prop @ tie).mul(6.).tanh() * tie)[None]).sum(1)
        support=(v * (tie * torch.tanh((q.T @ center)*5./len(q)))[None]).sum(1)
        # If the average sign is exactly zero, both orientations are
        # equivalent; the differentiable single-query branch breaks symmetry.
        return support*self.log_scale.exp().clamp(max=32) + v @ (quality*3).softmax(0), (base,v)


def error(p,y):
    return int(min((p!=y).sum(),(p==y).sum()))


def evaluate(m,seeds):
    vals=[]
    m.eval()
    with torch.inference_mode():
        for seed in seeds:
            b,y,_,_=scene(seed)
            p,edges=m(*pack(b))
            vals.append(dict(seed=seed,n=len(y),wrong=error(p.numpy()>0,y),
                             pair=float(((edges[1].numpy()>0)==(y[:,None]==y[None])).mean())))
    return vals


def visualize(m,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(len(PLOT),2,figsize=(7,10),squeeze=False)
    m.eval()
    with torch.inference_mode():
        for axes,seed in zip(ax,PLOT):
            b,y,_,truth=scene(seed)
            logits,_=m(*pack(b))
            p=(logits.numpy()>0).astype(int)
            if (p!=y).sum()>(p==y).sum():p=1-p
            real=truth(np.linspace(0,48,200)); t=np.array([r.time for r in b])
            for j,(a,l) in enumerate(zip(axes,(y,p))):
                x,ready,_=apply(b,[np.array([.003]) for _ in b],l)
                for k,color in enumerate(('tab:blue','tab:orange')):
                    a.plot(*real[:,k].T,ls='--',c='.55',lw=1.)
                    ii=np.flatnonzero((l==k)&ready); ii=ii[t[ii].argsort()]
                    a.plot(*x[ii,:2].T,'.-',c=color,ms=2,lw=.9)
                a.set(aspect='equal',
                      xlim=(real[:,:,0].min()-.16,real[:,:,0].max()+.16),
                      ylim=(real[:,:,1].min()-.16,real[:,:,1].max()+.16))
                if j==0:a.set_ylabel(str(seed))
                if seed==PLOT[0]:a.set_title(('Correct assignments','Learned assignments, no hints')[j])
    fig.suptitle('First gate: separated cars, only scalar measurements')
    fig.tight_layout()
    fig.savefig(out,dpi=140)


def atomic(save,path):
    tmp=path.with_suffix('.tmp');torch.save(save,tmp);tmp.replace(path)


def main(out,steps):
    torch.set_num_threads(3)
    torch.manual_seed(5347)
    m=Consensus()
    opt=torch.optim.AdamW(m.parameters(),lr=.00075)
    resume=out/'resume.pt'; earliest=0; best=float('inf')
    if resume.exists():
        ck=torch.load(resume,weights_only=True)
        m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        earliest=ck['step'];best=ck['best']
    for i in range(earliest+1,steps+1):
        m.train()
        b,y,_,_=scene(468000+i)
        p,(base,e)=m(*pack(b))
        label=torch.as_tensor(y).float()
        true_pair=(label[:,None]==label[None]).float()
        supervised=F.binary_cross_entropy_with_logits(e,true_pair)+.4*F.binary_cross_entropy_with_logits(base,true_pair)
        curve=torch.stack((F.binary_cross_entropy_with_logits(p,label),F.binary_cross_entropy_with_logits(-p,label))).amin()
        loss=supervised+.8*curve
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
        opt.step()
        if i%200==0 or i==steps:
            v=evaluate(m,VAL)
            errs=sum(x['wrong'] for x in v)
            exact=sum(x['wrong']==0 for x in v)
            print(i, 'validation errors',errs, 'exact',exact,flush=True)
            if errs<best:
                best=errs
                atomic(dict(model=m.state_dict(),step=i),out/'best.pt')
            atomic(dict(model=m.state_dict(),optimizer=opt.state_dict(),step=i,best=best),resume)
            if not errs: break
    ck=torch.load(out/'best.pt',weights_only=True)
    m.load_state_dict(ck['model'])
    cases=evaluate(m,TEST)
    summary=dict(step=ck['step'],scenes=len(cases),exact=sum(x['wrong']==0 for x in cases),
                 n=sum(x['n'] for x in cases),wrong=sum(x['wrong'] for x in cases))
    print(summary,flush=True)
    (out/'results.json').write_text(json.dumps(dict(summary=summary,cases=cases),indent=2))
    visualize(m,out/'consensus-tracks.png')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--steps',type=int,default=2800)
    a.add_argument('--out',type=Path,default=DIR/'easy_consensus_result')
    args=a.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    main(args.out,args.steps)
