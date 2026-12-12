"""First repair curriculum: two widely separated cars, sparse wrong labels."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from core import Report, ReportEncoder, RawAssociator, pack
from kalman import apply

DIR = Path(__file__).parent


def scene(seed):
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2*np.pi)
    advance = np.array([np.cos(phi), np.sin(phi)])
    lateral = advance[::-1] * [-1, 1]
    origin = rng.uniform(-.35,.35,2)
    sep = rng.uniform(.75,1.25)
    speeds = rng.uniform(.008,.018,2)
    bends = rng.uniform(-.065,.065,2)
    freq = rng.uniform(.075,.125,2)
    def truth(t):
        tau = np.atleast_1d(t)[:,None] - 24
        along = tau*speeds + .029*np.sin(tau*freq)
        cross = sep*np.array([-.5,.5]) + bends*np.sin(tau*freq)
        pos = origin + along[:,:,None]*advance + cross[:,:,None]*lateral
        return pos
    angle = rng.uniform(0, 2*np.pi)
    items = []
    for j in range(int(rng.integers(3,6))):
        theta = angle + j*np.pi/3 + rng.uniform(-.2,.2)
        row = np.array([np.cos(theta),np.sin(theta),0.,0.])
        for who in range(2):
            # Independently timed reports; neither position nor source ID is exported.
            ts = rng.uniform(0,3)+np.cumsum(rng.uniform(3.,5.,12))
            ts = ts[ts<48]
            zz = truth(ts)[:,who] @ row[:2] + rng.normal(0,.003,len(ts))
            for time,z in zip(ts,zz):
                sg = rng.choice([-1.,1.])
                items.append((Report(float(time),np.array([z*sg]),row[None]*sg),who))
    rng.shuffle(items)
    reports, y = zip(*items)
    y = np.asarray(y)
    if rng.random()<.5:
        y=1-y
        original_truth=truth
        def truth(t):
            return original_truth(t)[:,::-1]
    corrupt = y.copy()
    count = int(rng.integers(0,5))
    idx = rng.choice(len(y),count,replace=False)
    corrupt[idx] = 1-corrupt[idx]
    return reports,y,corrupt,truth


class Repair(nn.Module):
    """Read each proposed track separately, conditioned on the report being scored."""
    def __init__(self,w=40):
        super().__init__()
        self.embed=ReportEncoder(4,w)
        self.key=nn.Linear(w,w)
        self.query=nn.Linear(w,w)
        self.value=nn.Linear(w,w)
        self.scorer=nn.Sequential(nn.Linear(3*w,w),nn.GELU(),nn.Linear(w,1))

    def forward(self,t,zj,valid,initial):
        h=self.embed(t,zj,valid)
        q,k,v=self.query(h),self.key(h),self.value(h)
        n,w=h.shape
        s=q@k.T / w**.5
        # Exclude the item under review from the track context it is testing.
        g=initial.max().item()+1
        allowed=F.one_hot(initial,g).T[None].bool() & ~torch.eye(n,dtype=torch.bool,device=h.device)[:,None]
        attention=s[:,None,:].masked_fill(~allowed,-1e4).softmax(-1)*allowed
        pooled=attention @ v
        same=h[:,None].expand(-1,g,-1)
        features=torch.cat((same,pooled,same*pooled),-1)
        return self.scorer(features).squeeze(-1)+F.one_hot(initial,g).float()


def check(repair,seeds,incumbent=None):
    ans=[]
    with torch.inference_mode():
        for seed in seeds:
            b,y,hint,_=scene(seed)
            p=repair(*pack(b),torch.as_tensor(hint)).argmax(1).numpy()
            wrong=hint!=y
            result={'seed':seed,'injected':int(wrong.sum()),'fixed':int((wrong&(p==y)).sum()),
                    'new_errors':int((~wrong&(p!=y)).sum()),'reports':len(y)}
            if incumbent is not None:
                q=incumbent(b)
                exact=(np.array_equal(q==q[0],y==y[0]) and np.all(q>=0)
                       and len(np.unique(q))==2)
                result.update(incumbent_groups=int(len(np.unique(q[q>=0]))),
                              incumbent_exact=bool(exact))
            ans.append(result)
    return ans


def plot(repair, incumbent, dest, seeds=(451010,451011,451012)):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(seeds),4,figsize=(13,8),squeeze=False)
    for ar,seed in zip(axes,seeds):
        b,y,st,truth=scene(seed)
        t=np.array([q.time for q in b])
        p=repair(*pack(b),torch.as_tensor(st)).argmax(1).numpy()
        true=truth(np.linspace(0,48,200))
        for ax,lbl,title in zip(ar,(y,incumbent(b),st,p),
                                ('Correct assignments','Raw model, no hints','Before repair','After repair')):
            x,use,_=apply(b,[np.array([.003]) for _ in b],lbl)
            for tr in true.transpose(1,0,2):
                ax.plot(*tr.T,color='.55',ls='--',lw=1.)
            for k in np.unique(lbl[lbl>=0]):
                ii=np.flatnonzero((lbl==k)&use)
                ii=ii[np.argsort(t[ii])]
                if len(ii):
                    ax.plot(*x[ii,:2].T,'.-',lw=.9,ms=2.5,c=plt.get_cmap('tab20')(int(k)%20))
            ax.set(xlim=(true[:,:,0].min()-.17,true[:,:,0].max()+.17),
                   ylim=(true[:,:,1].min()-.17,true[:,:,1].max()+.17),aspect='equal')
            if seed==seeds[0]:
                ax.set_title(title)
        ar[0].set_ylabel(str(seed))
    fig.suptitle('Easy gate: separated cars, projection-only observations')
    fig.tight_layout()
    fig.savefig(dest,dpi=132)


def main(out, steps):
    torch.set_num_threads(2)
    torch.manual_seed(1221)
    model=Repair()
    opt=torch.optim.AdamW(model.parameters(),lr=.0014)
    val=tuple(range(450100,450124))
    best=float('inf')
    for step in range(1,steps+1):
        b,y,h,_=scene(452000+step)
        p=model(*pack(b),torch.as_tensor(h))
        a=F.cross_entropy(p,torch.as_tensor(y),reduction='none')
        loss=(a*torch.as_tensor(np.where(y==h,1.,6.),dtype=a.dtype)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%100==0 or step==steps:
            model.eval()
            v=check(model,val)
            errs=sum(x['injected']-x['fixed']+x['new_errors'] for x in v)
            print(step, 'validation errors', errs, flush=True)
            if errs<best:
                best=errs
                torch.save({'model':model.state_dict(),'step':step},out/'easy_repair.pt')
            model.train()
    ck=torch.load(out/'easy_repair.pt',weights_only=True)
    model.load_state_dict(ck['model'])
    model.eval()
    inc=RawAssociator(DIR/'holistic_masked.pt',clutter_offset=-.75)
    r=check(model,range(451000,451064),inc)
    summary={k:sum(x[k] for x in r) for k in ('reports','injected','fixed','new_errors','incumbent_exact')}
    summary.update(best_step=ck['step'],scenes=len(r),
                   completely_fixed=sum(x['injected']==x['fixed'] and x['new_errors']==0 for x in r),
                   incumbent_groups=sorted({x['incumbent_groups'] for x in r}))
    print(summary,flush=True)
    (out/'easy_repair_result.json').write_text(json.dumps({'summary':summary,'scenes':r},indent=2))
    with torch.inference_mode():
        plot(model,inc,out/'easy_repair_paths.png')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',default=800,type=int)
    ap.add_argument('--out',default=DIR/'easy_gate_result',type=Path)
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    main(a.out,a.steps)
