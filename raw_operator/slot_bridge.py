"""One shared birth/repair pass, trained with name-free matched memberships."""
from pathlib import Path
import argparse
import json
import fcntl
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from core import ReportEncoder, pack
from easy_consensus import atomic
from fit_evidence import assignment_scores
from repair_curriculum import case


class CandidatePeerVote(nn.Module):
    """Learn slot-conditioned report-to-report evidence before hard assignment."""
    def __init__(self,d=48,basis=12,value=24):
        super().__init__()
        self.key=nn.Linear(d,basis)
        self.query=nn.Linear(d,basis)
        self.value=nn.Linear(d,value)
        self.clutter_slot=nn.Parameter(torch.zeros(d))
        self.vote=nn.Sequential(nn.Linear(2*d+value+2,48),nn.GELU(),nn.Linear(48,1))
        nn.init.zeros_(self.vote[-1].weight);nn.init.zeros_(self.vote[-1].bias)

    def forward(self,h,slots,logits):
        # Predicted distributions, not truth or the eventual hard argmax.
        responsibility=logits.softmax(-1)
        key=F.softplus(self.key(h));query=F.softplus(self.query(h));val=self.value(h)
        # Contract in basis space: no N x N materialization in this module.
        weight=torch.einsum('nk,nb->kb',responsibility,key)
        tally=torch.einsum('nk,nb,nv->kbv',responsibility,key,val)
        denom=query@weight.T
        summed=torch.einsum('nb,kbv->nkv',query,tally)
        # Remove the queried report's direct vote, not indirect context through h.
        self_weight=(query*key).sum(-1)[:,None]*responsibility
        denom=(denom-self_weight).clamp_min(0.)
        summed=summed-self_weight[:,:,None]*val[:,None,:]
        mean=summed/denom.clamp_min(1e-4)[:,:,None]
        k=logits.size(1)
        q=torch.cat((slots,self.clutter_slot[None]),0)
        x=torch.cat((h[:,None,:].expand(-1,k,-1),q[None,:,:].expand(len(h),-1,-1),mean,
                     torch.log1p(denom)[:,:,None],responsibility[:,:,None]),-1)
        return self.vote(x).squeeze(-1)


def information_channels(zj,mask):
    """Unweighted additive coefficients of sum (z-Jx)^2; no inversion."""
    # The constant, linear, and quadratic terms retain raw measurement
    # constraints, including unconstrained directions. No point estimate.
    z=zj[...,0]*mask.to(zj.dtype)
    j=zj[...,1:]*mask[...,None].to(zj.dtype)
    gram=j.transpose(1,2)@j
    linear=(j*z[...,None]).sum(1)
    energy=z.square().sum(1,keepdim=True)
    return torch.cat((gram.flatten(1),linear,energy),-1)


class SlotPass(nn.Module):
    def __init__(self, d=48, capacity=12, *, joint=False, information=False):
        super().__init__()
        self.capacity=capacity
        self.embed=ReportEncoder(4,d)
        enc=nn.TransformerEncoderLayer(d,4,2*d,0.,batch_first=True,norm_first=True)
        self.scene=nn.TransformerEncoder(enc,2,enable_nested_tensor=False)
        self.empty_queries=nn.Parameter(torch.randn(capacity,d)*.25)
        self.history=nn.Sequential(nn.Linear(d+2,d),nn.GELU(),nn.Linear(d,d))
        self.read=nn.MultiheadAttention(d,4,batch_first=True)
        self.interact=nn.MultiheadAttention(d,4,batch_first=True)
        self.norm1=nn.LayerNorm(d);self.norm2=nn.LayerNorm(d)
        self.key=nn.Linear(d,d); self.query=nn.Linear(d,d)
        self.present=nn.Linear(d,1)
        self.clutter=nn.Sequential(nn.Linear(d+2,d),nn.GELU(),nn.Linear(d,1))
        self.fit=nn.Sequential(nn.Linear(4,d),nn.GELU(),nn.Linear(d,1))
        self.peer=CandidatePeerVote(d) if joint else None
        self.information=(nn.Sequential(nn.Linear(21,d),nn.GELU(),nn.Linear(d,d))
                          if information else None)
        if self.information is not None:
            nn.init.zeros_(self.information[-1].weight);nn.init.zeros_(self.information[-1].bias)

    def encode(self,t,z,v):
        h=(self.embed(t,z,v)+self.embed(t,-z,v))*.5
        if self.information is not None:
            a=information_channels(z,v)
            h=h+self.information(a.sign()*torch.log1p(a.abs()))
        return self.scene(h[None])[0]

    def forward(self,h,prev,own,fit,strong):
        k=self.capacity
        member=F.one_hot(prev,k+1)[:,:k].to(h.dtype)
        mass=member.sum(0)
        occupied=mass>0
        mean=(member.T@h)/mass.clamp_min(1)[:,None]
        own_mean=(member.T@own)/mass.clamp_min(1)
        history=self.history(torch.cat((mean,torch.log1p(mass)[:,None],own_mean[:,None]),-1))
        # Existing groups use only their members, never their integer IDs.
        # Empty groups get a set of distinct anonymous queries; renaming
        # empty IDs can change which name a query gets, not which queries exist.
        rank=((~occupied).long().cumsum(0)-1).clamp_min(0)
        q=torch.where(occupied[:,None],history,self.empty_queries[rank])
        q=self.norm1(q+self.read(q[None],h[None],h[None],need_weights=False)[0][0])
        q=self.norm2(q+self.interact(q[None],q[None],q[None],need_weights=False)[0][0])
        present=self.present(q).squeeze(-1)
        evidence=torch.stack((fit,strong.to(h.dtype),own[:,None].expand_as(fit),member),-1)
        raw=(self.key(h)@self.query(q).T)/h.size(1)**.5
        track=raw+.5*present[None]+self.fit(evidence).squeeze(-1)
        clutter=self.clutter(torch.cat((h,own[:,None],(prev==k).to(h.dtype)[:,None]),-1))
        logits=torch.cat((track,clutter),1)
        if self.peer is not None: logits=logits+self.peer(h,q,logits)
        return logits,present


def matched_loss(logits,present,truth,k,*,identity_weight=0.):
    tracks=torch.unique(truth[truth!=k])
    if len(tracks)>k:
        raise ValueError("truth exceeds track-slot capacity")
    logp=logits.log_softmax(1)
    target=torch.full_like(truth,k)
    occupied=torch.zeros_like(present)
    if len(tracks):
        with torch.no_grad():
            cost=torch.stack([-logp[truth==g,:k].sum(0) for g in tracks])
            rows,cols=linear_sum_assignment(cost.detach().cpu().numpy())
            for row,col in zip(rows,cols):target[truth==tracks[row]]=int(col)
            occupied[cols]=1.
    loss=F.nll_loss(logp,target)+.3*F.binary_cross_entropy_with_logits(present,occupied)
    if identity_weight and len(tracks)>1:
        real=target<k
        lp=logp[real]
        correct=lp.gather(1,target[real,None]).squeeze(1)
        with torch.no_grad():
            other=(lp[:,:k].exp().sum(1)-correct.exp()).clamp_min_(0.)
        # Learn the correct tracked identity, not simply to output clutter.
        # Mass on other slots only sets the example weight, not the target.
        loss=loss+identity_weight*(-other*correct).mean()
    return loss


def unassigned_loss(logits, previous, truth, k):
    """Class-balanced real-vs-clutter supervision where KF has no current score.

    This is not a candidate score, threshold, or extra input. Include all track
    candidates so the loss is invariant to their permutation.
    """
    unassigned=previous==k
    real=truth!=k
    odds=torch.logsumexp(logits[:,:k],dim=1)-logits[:,k]
    pieces=[]
    for group,sign in ((real,1.),(~real,-1.)):
        mask=unassigned & group
        if mask.any(): pieces.append(F.softplus(-sign*odds[mask]).mean())
    return torch.stack(pieces).mean() if pieces else logits.sum()*0.


def rollout(model,reports,raw,prev,passes=2,*,assignments=None):
    h=model.encode(*raw)
    k=model.capacity
    noise=[np.full(len(r.z),.004) for r in reports]
    ret=[]
    contamination=getattr(model,"fit_contamination",0.)
    uncertainty=getattr(model,"uses_uncertainty",False)
    for _ in range(passes):
        if assignments is not None: assignments.append(prev)
        forward=assignment_scores(reports,noise,prev.numpy(),k,contamination=contamination,return_uncertainty=uncertainty)
        own,fit,strong=forward[:3]
        scale=lambda x:torch.as_tensor(np.sign(x)*np.log1p(np.abs(x))/5.,dtype=h.dtype)
        aux={}
        if getattr(model,'uses_reverse',False):
            from fit_evidence import reverse_assignment_scores
            backward_pack=reverse_assignment_scores(reports,noise,prev.numpy(),k,contamination=contamination,return_uncertainty=uncertainty)
            rev,backward,ready=backward_pack[:3]
            aux['reverse']=(scale(rev),scale(backward),torch.as_tensor(ready))
            if uncertainty: aux["uncertainty"]=(torch.as_tensor(forward[3],dtype=h.dtype),
                                               torch.as_tensor(backward_pack[3],dtype=h.dtype))
        out=model(h,prev,scale(own),scale(fit),torch.as_tensor(strong),**aux)
        ret.append(out)
        prev=out[0].detach().argmax(1)
    return ret,prev


def scene(seed,mode,k=12,*,drop_fraction=None):
    b,x,_,truth,_=case(seed,k,raw=True,regime='clean')
    h=truth.clone()
    rng=np.random.default_rng(seed+94133)
    live=np.unique(truth[truth<k].numpy())
    if mode=='short-drop' and len(live):
        # Simulate a target that transmits only during a short interval.
        # Reports outside that interval never enter this example.
        lab=int(rng.choice(live))
        idx=np.flatnonzero(truth.numpy()==lab)
        idx=idx[np.argsort([b[i].time for i in idx])]
        length=min(len(idx),int(rng.integers(6,13)))
        a=int(rng.integers(len(idx)-length+1))
        keep=np.ones(len(b),dtype=bool)
        keep[idx[:a]]=False;keep[idx[a+length:]]=False
        b=[r for r,m in zip(b,keep) if m]
        x=pack(b);truth=truth[torch.as_tensor(keep)]
        h=truth.clone();h[h==lab]=k
    elif mode=='partial-drop' and len(live):
        if drop_fraction is None or not 0. <= drop_fraction <= 1.:
            raise ValueError('partial-drop requires a fraction between zero and one')
        # Only assignments are erased; the measurements and target partition
        # stay byte-for-byte identical to the clean case.
        victim=min(live,key=lambda j:int((truth.numpy()==j).sum()))
        idx=np.flatnonzero(truth.numpy()==victim)
        missing=int(np.ceil(len(idx)*drop_fraction))
        h[rng.choice(idx,missing,replace=False)]=k
    elif mode=='drop' and len(live):
        # Removes an entire provisional track, never its observations.
        labels=truth.numpy()
        short=min(live,key=lambda j:int((labels==j).sum()))
        h[h==int(short)]=k
    elif mode=='fake':
        free=np.setdiff1d(np.arange(k),live)
        clutter=np.flatnonzero(truth.numpy()==k)
        idx=rng.choice(clutter,min(len(clutter),int(rng.integers(2,5))),replace=False)
        h[idx]=int(rng.choice(free))
    elif mode=='scatter' and len(live):
        for idx in rng.choice(len(h),int(rng.integers(1,5)),replace=False):
            h[idx]=int(rng.choice(np.setdiff1d(np.r_[live,k],int(h[idx]))))
    elif mode=='cold':
        h.fill_(k)
    return b,x,h,truth


def grade(pred,truth,k):
    p=torch.unique(pred[pred<k]); g=torch.unique(truth[truth<k])
    correct=int(((pred==k)&(truth==k)).sum())
    covered=0
    if len(p) and len(g):
        inter=((truth[:,None]==g[None]).float().T@(pred[:,None]==p[None]).float()).numpy()
        i,j=linear_sum_assignment(-inter)
        covered=int(inter[i,j].sum())
    return len(p)==len(g),(correct+covered)==len(truth),covered,int((truth<k).sum()),int(((pred<k)&(truth==k)).sum())


@torch.no_grad()
def validate(m,n=32):
    m.eval()
    ret={}
    for mode in ('clean','scatter','drop','fake','cold','short-drop'):
        by_count={}
        for seed in range(546000,546000+n):
            b,x,h,y=scene(seed,mode,m.capacity)
            _,p=rollout(m,b,x,h)
            ntrue=seed%4
            by_count.setdefault(ntrue,np.zeros(5,dtype=int))
            by_count[ntrue]+=grade(p,y,m.capacity)
        ret[mode]={c:v.tolist() for c,v in by_count.items()}
    return ret


def curriculum(step,ramp):
    mode=('clean','scatter','drop','fake','scatter')[((step-1)//4)%5]
    if not ramp or mode!='drop':
        return mode,None
    # Replay full deletion throughout. On other drop scenes gradually
    # increase the erased fraction, keeping previous-stage replay above.
    block=(step-1)//20
    if block%4==0:return 'drop',None
    lo,hi=((.05,.35) if step<=2000 else (.25,.75) if step<=4000 else (.55,.95))
    rng=np.random.default_rng(523991+step)
    return 'partial-drop',float(rng.uniform(lo,hi))


def run(out,steps,check_every,*,short=False,warm=None,balanced=False,stream_override=None,joint=False,information=False,ramp=False):
    if ramp and short: raise ValueError('Use one intervention per comparison')
    torch.set_num_threads(2);torch.manual_seed(19151)
    out.mkdir(exist_ok=True,parents=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m=SlotPass(joint=joint,information=information);opt=torch.optim.AdamW(m.parameters(),lr=.0005)
        step0=0; active=0.; stream=stream_override if stream_override is not None else (666000 if warm is not None else 656000)
        ck=out/'resume.pt'
        if ck.exists():
            c=torch.load(ck,weights_only=True)
            if bool(c.get('short_curriculum',False))!=short:raise ValueError('Use a new run directory when changing the curriculum')
            if bool(c.get('balanced_unassigned',False))!=balanced:raise ValueError('Use a new run directory when changing the objective')
            if bool(c.get('joint_proposal',False))!=joint:raise ValueError('Use a new run directory when changing architecture')
            if bool(c.get('information_token',False))!=information:raise ValueError('Use a new run directory when changing representation')
            if bool(c.get('ramp_curriculum',False))!=ramp:raise ValueError('Use a new run directory when changing curriculum')
            m.load_state_dict(c['model']);opt.load_state_dict(c['opt'])
            step0=c['step'];active=c['active'];stream=c.get('stream',stream)
        elif warm is not None:
            c=torch.load(warm,weights_only=True)
            missing,unexpected=m.load_state_dict(c['model'],strict=False)
            if unexpected or any(not k.startswith(('peer.','information.')) for k in missing):raise ValueError('Incompatible warm start')
        start=time.monotonic()
        for step in range(step0+1,steps+1):
            m.train()
            mode,frac=curriculum(step,ramp)
            if short and mode=='drop' and ((step-1)//20)%2==0:mode='short-drop'
            b,x,h,y=scene(stream+step,mode,m.capacity,drop_fraction=frac)
            priors=[]
            vals,_=rollout(m,b,x,h,assignments=priors if balanced else None)
            loss=torch.stack([matched_loss(p,o,y,m.capacity) for p,o in vals]).mean()
            if balanced:
                loss=loss+.5*torch.stack([unassigned_loss(p,hist,y,m.capacity) for (p,_),hist in zip(vals,priors)]).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
            if step%check_every==0 or step==steps:
                elapsed=active+time.monotonic()-start
                atomic(dict(step=step,active=elapsed,model=m.state_dict(),opt=opt.state_dict(),short_curriculum=short,stream=stream,balanced_unassigned=balanced,joint_proposal=joint,information_token=information,ramp_curriculum=ramp),ck)
                print(json.dumps(dict(step=step,active=elapsed,validation=validate(m))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path(__file__).parent/'slot_bridge_run')
    p.add_argument('--steps',type=int,default=6000)
    p.add_argument('--check-every',type=int,default=400)
    p.add_argument('--short-curriculum',action='store_true')
    p.add_argument('--warm',type=Path)
    p.add_argument('--balanced-unassigned',action='store_true')
    p.add_argument('--stream',type=int)
    p.add_argument('--joint-proposal',action='store_true')
    p.add_argument('--information-token',action='store_true')
    p.add_argument('--ramp-curriculum',action='store_true')
    a=p.parse_args()
    run(a.out,a.steps,a.check_every,short=a.short_curriculum,warm=a.warm,balanced=a.balanced_unassigned,stream_override=a.stream,joint=a.joint_proposal,information=a.information_token,ramp=a.ramp_curriculum)
