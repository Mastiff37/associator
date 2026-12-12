"""Dedicated first curriculum rung. Intentionally cannot advance to cold start."""
import argparse
import fcntl
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from core import ReportEncoder,pack,decode
from fit_evidence import predictive_llr
from unknown_iterate import variable_scene
from easy_consensus import atomic,DIR

VAL=range(510000,510096)
TEST=range(511000,511096)
MIN_SCENES=6000
CHECK=400

class SparseRepair(nn.Module):
    """Change a supplied partition only when learned evidence supports it."""
    def __init__(self,w=40,with_current_score=False):
        super().__init__()
        self.with_current_score=with_current_score
        self.embed=ReportEncoder(4,w)
        self.left=nn.Linear(w,32)
        self.right=nn.Linear(w,32)
        self.pair=nn.Sequential(nn.Linear(32,32),nn.GELU(),nn.Linear(32,3))
        self.track=nn.Sequential(nn.Linear(w+7+with_current_score,56),nn.GELU(),nn.Linear(56,1))
        self.clutter=nn.Sequential(nn.Linear(w+2+with_current_score,40),nn.GELU(),nn.Linear(40,1))
        self.retain=nn.Parameter(torch.tensor(2.1))

    def forward(self,t,z,valid,hint,fit,fit_mask,k,current=None):
        h=.5*(self.embed(t,z,valid)+self.embed(t,-z,valid))
        a=self.pair(self.left(h)[:,None]*self.right(h)[None])
        a=.5*(a+a.transpose(0,1))
        u=F.one_hot(hint,k+1).T[:k].bool()
        allowed=u[None]&~torch.eye(len(h),dtype=torch.bool,device=h.device)[:,None]
        count=allowed.sum(-1).clamp_min(1)
        e=a[:,:,0][:,None]
        att=a[:,:,1][:,None].masked_fill(~allowed,-1e4).softmax(-1)*allowed
        masked=e.masked_fill(~allowed,-12.)
        avg=(e*allowed).sum(-1)/count
        inertia=(hint[:,None]==torch.arange(k,device=h.device)[None]).to(h.dtype)
        support=torch.stack((avg,(e*att).sum(-1),masked.max(-1).values,
                            torch.log1p(count)/5,fit,fit_mask.to(h.dtype),inertia),-1)
        if self.with_current_score:
            support=torch.cat((support,current[:,None,None].expand(-1,k,1)),-1)
        tr=self.track(torch.cat((h[:,None].expand(-1,k,-1),support),-1)).squeeze(-1)
        tr=tr.masked_fill(~u.any(1)[None],-1e4)
        # All-clutter cases deliberately contain no track candidates at this
        # rung; the later birth stage will be a different test.
        emax=masked.max(-1).values.max(-1).values
        c=(h,emax[:,None],(hint==k)[:,None])
        if self.with_current_score:c=(*c,current[:,None])
        cl=self.clutter(torch.cat(c,-1))
        raw=torch.cat((tr,cl),1)
        return raw+self.retain.clamp_min(0)*F.one_hot(hint,k+1),a[:,:,0]


def case(seed,k=8,*,raw=False,regime=None):
    n=seed%4
    b,y,_=variable_scene(seed,n)
    rng=np.random.default_rng(2477+seed)
    mapping=rng.permutation(k)[:n]
    target=np.full(len(y),k,dtype=np.int64)
    if n:target[y>=0]=mapping[y[y>=0]]
    old=target.copy()
    if n and ((seed%7 and regime is None) or regime=='cascade'):
        if regime=='cascade':
            # Still only sparse label corruption. Guarantee one early
            # misassignment, with otherwise ordinary fresh mistakes.
            ordered=np.argsort([u.time for u in b])
            early=rng.choice(ordered[:max(1,len(y)//3)])
            tail=ordered[ordered!=early]
            idx=np.r_[early,rng.choice(tail,int(rng.integers(0,4)),replace=False)]
        else:
            idx=rng.choice(len(y),int(rng.integers(1,5)),replace=False)
        for i in idx:
            alternatives=np.setdiff1d(np.r_[mapping,k],target[i])
            old[i]=rng.choice(alternatives)
    if raw:return b,pack(b),torch.from_numpy(old),torch.from_numpy(target),k
    # KF sees only the corrupted input, not simulator target assignments.
    f,mask=predictive_llr(b,[np.array([.004]) for _ in b],old,k)
    f=np.sign(f)*np.log1p(np.abs(f))/5.
    return (*pack(b),torch.from_numpy(old),torch.from_numpy(f).float(),
            torch.from_numpy(mask),k),torch.from_numpy(target)


def counts(p,h,y):
    initially=h!=y
    return torch.stack((initially.sum(),(initially&(p==y)).sum(),
                        ((p!=y)&~initially).sum(),(~initially).sum(),
                        ((p!=y)&~initially&~initially.any()).sum())).numpy()


@torch.no_grad()
def validate(m,bank):
    totals=np.zeros(5,dtype=np.int64)
    by_count={n:np.zeros(5,dtype=np.int64) for n in range(4)}
    m.eval()
    for inp,y,truth_count in bank:
        p=m(*inp)[0].argmax(1)
        c=counts(p,inp[3],y)
        totals+=c;by_count[truth_count]+=c
    wrong,fixed,new,clean,clean_cases=map(int,totals)
    return dict(injected=wrong,fixed=fixed,new=new,correct_inputs=clean,new_on_clean_scenes=clean_cases,
                remaining=wrong-fixed+new,by_count={n:s.tolist() for n,s in by_count.items()})


def meets_quality_gate(v):
    if not v['injected']:return False
    if v['fixed']<.80*v['injected'] or v['new']>.005*v['correct_inputs']:return False
    return all(w==0 or (f>=.70*w and e<=.008*c) for w,f,e,c,_ in v['by_count'].values())


def status(out,**x):
    p=out/'status.tmp';p.write_text(json.dumps(dict(heartbeat=time.time(),**x),indent=2));p.replace(out/'status.json')


def run(out):
    torch.set_num_threads(2)
    lock=(out/'run.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Trainer already active.')
    torch.manual_seed(6059)
    m=SparseRepair()
    opt=torch.optim.AdamW(m.parameters(),lr=.0008)
    first=0; history=[];best=float('inf'); hits=0;stale=0;terminal=None
    last=out/'resume.pt'
    if last.exists():
        c=torch.load(last,weights_only=True)
        m.load_state_dict(c['model']);opt.load_state_dict(c['optim'])
        first=c['step']; history=c['history'];best=c['best'];hits=c['hits'];stale=c['stale']
        terminal=c.get('terminal')
    if terminal:
        status(out,phase=terminal,step=first)
        return
    status(out,phase='building_validation',step=first)
    bank=[(*case(s),s%4) for s in VAL]
    for i in range(first+1,10**8):
        m.train()
        inp,y=case(521000+i)
        if i%4==1:
            # Fit availability varies; do not learn that absence is evidence
            # for clutter, and keep a raw-only diagnostic possible.
            inp=(*inp[:4],torch.zeros_like(inp[4]),torch.zeros_like(inp[5]),inp[6])
        p,e=m(*inp)
        h=inp[3]
        a=F.cross_entropy(p,y,reduction='none')
        w=torch.where(h==y,1.,5.)
        real=y<inp[-1]
        row=real[:,None]&real[None]
        pair=F.binary_cross_entropy_with_logits(e[row],(y[:,None]==y[None])[row].float()) if row.any() else p.new_zeros(())
        loss=(w*a).mean()+.35*pair
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
        if i%20==0:status(out,phase='training_sparse',step=i)
        if i%CHECK==0:
            v=validate(m,bank);q=v['remaining']
            hits=hits+1 if meets_quality_gate(v) else 0
            if q<best: best=q; stale=0; atomic(dict(model=m.state_dict(),step=i),out/'best.pt')
            else:stale+=1
            if stale in (4,8):
                for group in opt.param_groups:group['lr']*=.5
            if i>=MIN_SCENES and hits>=3:terminal='sparse_validation_passed'
            if i>=MIN_SCENES and stale>=12 and not terminal:terminal='sparse_plateau_needs_fix'
            history.append(dict(step=i,validation=v,consecutive_passes=hits,stale=stale))
            atomic(dict(model=m.state_dict(),optim=opt.state_dict(),step=i,history=history,
                        best=best,hits=hits,stale=stale,terminal=terminal),last)
            print(json.dumps(history[-1]),flush=True)
            status(out,phase=terminal or 'training_sparse',step=i,consecutive_passes=hits,stale=stale)
            if terminal:
                if terminal=='sparse_validation_passed':
                    # Test the checkpoint that repeatedly passed; verify it
                    # independently before deciding on the next regime.
                    b=[(*case(s),s%4) for s in TEST]
                    v=validate(m,b)
                    (out/'test.json').write_text(json.dumps(v,indent=2))
                    print('independent sparse check',v,flush=True)
                break


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=DIR/'repair_sparse_run')
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);run(a.out)
