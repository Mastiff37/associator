"""One shared set-to-partition network, with independently recomputed causal scores."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from fit_evidence import predictive_llr
from maneuver import MOTION
from maneuver_model import ManeuverReadout
from repair_rescored import normalized
from sensor_scene import independent_scene


def scene(seed):
    # Make the simulator's false alarms match the scorer's normalized Gaussian reference.
    return independent_scene(seed,gaussian_clutter=True)


@dataclass
class Evidence:
    ids: np.ndarray
    llr: np.ndarray
    supported: np.ndarray
    current: np.ndarray
    current_supported: np.ndarray

    future: "Evidence | None" = None

    def totals(self,labels):
        assigned=labels>=0
        return dict(signed_sum=float(self.current.sum()),assigned=int(assigned.sum()),
                    scorable=int(self.current_supported.sum()),unscorable=int((assigned&~self.current_supported).sum()),
                    unassigned=int((~assigned).sum()))


def score(reports,noise,labels,*,both=False,clutter_shift=None):
    labels=np.asarray(labels)
    ids=np.unique(labels[labels>=0])
    index=np.where(labels>=0,np.searchsorted(ids,labels),-1)
    def direction(future):
        if len(ids):
            llr,supported=predictive_llr(reports,noise,index,len(ids),motion=MOTION,history_support=True,future=future)
        else:
            llr=np.zeros((len(labels),0));supported=np.zeros_like(llr,bool)
        if clutter_shift is not None:
            llr=llr+np.where(supported,np.asarray(clutter_shift)[:,None],0.)
        current=np.zeros(len(labels));own_mask=np.zeros(len(labels),bool)
        ii=np.flatnonzero(index>=0)
        current[ii]=llr[ii,index[ii]];own_mask[ii]=supported[ii,index[ii]]
        return Evidence(ids,llr,supported,current,own_mask)
    evidence=direction(False)
    if both:evidence.future=direction(True)
    return evidence


class ScoredPass(nn.Module):
    def __init__(self,contrast=False,recurrent=False,directional=False,use_future=True,report_presence=False):
        super().__init__()
        self.use_contrast=contrast
        self.report_presence=report_presence
        if report_presence:
            from report_presence import ReportPresence
            self.presence_head=ReportPresence()
        self.recurrent=recurrent
        self.directional=directional
        self.use_future=use_future
        if directional:
            self.direction=nn.Sequential(nn.Linear(15,40),nn.SiLU(),nn.Linear(40,1))
            nn.init.zeros_(self.direction[-1].weight);nn.init.zeros_(self.direction[-1].bias)
        if recurrent:
            self.keep=nn.Sequential(nn.Linear(10,32),nn.SiLU(),nn.Linear(32,1))
            nn.init.zeros_(self.keep[-1].weight);nn.init.zeros_(self.keep[-1].bias)
        self.curves=ManeuverReadout()
        self.curves.vacancies=nn.Parameter(torch.randn(4,48)*.1)
        with torch.no_grad():
            self.curves.curve.weight.zero_();self.curves.curve.bias.zero_()
            self.curves.log_ridge.fill_(-4.)
        self.edge=nn.Sequential(nn.Linear(10,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.assign=nn.Linear(64,1)
        self.reject=nn.Sequential(nn.Linear(32,24),nn.SiLU(),nn.Linear(24,1))

        if contrast:
            self.contrast=nn.Sequential(nn.Linear(8,24),nn.SiLU(),nn.Linear(24,1))
            nn.init.zeros_(self.contrast[-1].weight);nn.init.zeros_(self.contrast[-1].bias)

    def forward(self,raw,labels,evidence,scored=True,memory=None):
        ids=torch.as_tensor(evidence.ids)
        h=torch.as_tensor(labels)
        # Legacy curve encoder reserves 12 for null. Map arbitrary current IDs
        # around it; learned proposals are available even with no occupied group.
        dense=torch.searchsorted(ids,h)
        internal=torch.where(h<0,12,dense+(dense>=12).long())
        logits,err,_=self.curves(raw,internal)
        vacant=len(self.curves.vacancies)
        relative=(logits[:,:-1]-logits[:,-1:])/5
        members=F.pad((h[:,None]==ids).float(),(0,vacant))
        fit=F.pad(normalized(evidence.llr),(0,vacant))
        mask=F.pad(torch.from_numpy(evidence.supported).float(),(0,vacant))
        own=normalized(evidence.current)[:,None].expand_as(fit)
        own_ok=torch.from_numpy(evidence.current_supported).float()[:,None].expand_as(fit)
        if not scored:
            fit,mask,own,own_ok=[torch.zeros_like(v) for v in (fit,mask,own,own_ok)]
        mass=members.sum(0).clamp_min(1)
        quality=(fit*mask*members).sum(0)/mass
        features=torch.stack((relative,torch.log1p(100*err),members,fit,mask,own,own_ok,
                              quality.expand_as(fit),torch.log1p(mass).expand_as(fit)/5,(h<0).float()[:,None].expand_as(fit)),-1)
        enc=self.edge(features)
        context=enc.amax(1,keepdim=True)
        real=logits[:,:-1]+self.assign(torch.cat((enc,context.expand_as(enc)),-1)).squeeze(-1)
        if self.use_contrast:
            raw_llr=F.pad(torch.from_numpy(evidence.llr).float(),(0,vacant))
            current=torch.from_numpy(evidence.current).float()[:,None]
            incumbent_supported=own_ok.bool()|(h<0)[:,None]
            available=mask.bool() & incumbent_supported
            difference=torch.where(available,raw_llr-current,0.)
            best=raw_llr.masked_fill(~mask.bool(),-torch.inf).amax(1,keepdim=True)
            rival_gap=torch.where(mask.bool(),raw_llr-best,0.)
            scale=lambda v:torch.asinh(v)/3
            inputs=torch.stack((scale(difference),scale(rival_gap),available.float(),mask,
                                members,(h<0).float()[:,None].expand_as(fit),relative,torch.log1p(100*err)),-1)
            real=real+self.contrast(inputs).squeeze(-1)
        if self.directional:
            # Keep each directional candidate, incumbent, contrast and support separate.
            def channels(e, enabled):
                v=F.pad(torch.from_numpy(e.llr).float(),(0,vacant))
                ok=F.pad(torch.from_numpy(e.supported),(0,vacant))
                own=torch.from_numpy(e.current).float()[:,None].expand_as(v)
                own_ok=torch.from_numpy(e.current_supported)[:,None].expand_as(ok)
                valid=ok & (own_ok | (h<0)[:,None])
                delta=torch.where(valid,v-own,0.)
                values=(v.asinh(),ok.float(),own.asinh(),own_ok.float(),delta.asinh(),valid.float())
                return values if enabled else tuple(torch.zeros_like(a) for a in values)
            features=channels(evidence,scored)+channels(evidence.future,scored and self.use_future)
            features+= (members,relative.asinh(),torch.log1p(100*err))
            real=real+self.direction(torch.stack(features,-1)).squeeze(-1)
        full=torch.cat((real,logits[:,-1:]+self.reject(context[:,0])),1)
        if not self.recurrent:return full
        incumbent=torch.where(h<0,full.shape[1]-1,dense)
        incumbent_logit=full.gather(1,incumbent[:,None])
        alternatives=full.scatter(1,incumbent[:,None],-torch.inf)
        odds=incumbent_logit-alternatives.logsumexp(1,keepdim=True)
        if memory is None:memory=full.new_zeros((len(h),4))
        keep_features=torch.cat((memory,odds.asinh(),own[:,:1],own_ok[:,:1],(h<0).float()[:,None],
                                 full.softmax(1)[:,-1:],mask.mean(1,keepdim=True)),1)
        keep_odds=odds+self.keep(keep_features)
        # A normalized distribution over retaining the incumbent or making
        # any alternative assignment, including rejecting an assigned report.
        edit_logp=F.logsigmoid(-keep_odds)+alternatives.log_softmax(1)
        base=edit_logp.scatter(1,incumbent[:,None],F.logsigmoid(keep_odds))
        if self.report_presence:return self.presence_head(base,raw,err,fit,mask,members)
        return base


def loss(logits,truth,*,previous=None,edit_weight=0.):
    groups=torch.unique(truth[truth!=12])
    k=logits.shape[1]-1
    target=torch.full_like(truth,k)
    logp=logits.log_softmax(1)
    if len(groups):
        cost=torch.stack([-logp[truth==g,:k].sum(0) for g in groups])
        row,col=linear_sum_assignment(cost.detach().numpy())
        for i,j in zip(row,col):target[truth==groups[i]]=int(j)
    losses=F.nll_loss(logp,target,reduction='none')
    total=losses.mean()+(.25*losses[target==k].mean() if (target==k).any() else 0.)
    if previous is not None and edit_weight:
        from stage10 import attribution
        p=np.asarray(previous);y=truth.numpy()
        physical=attribution(p,y,12,pred_clutter=-1)[0]
        error=torch.from_numpy(((y!=12)&(physical!=y))|((y==12)&(p>=0)))
        if error.any():total=total+edit_weight*losses[error].mean()
    return total


def next_memory(logits,label,evidence):
    with torch.no_grad():
        top,ids=logits.topk(2,dim=1)
        incumbent=np.where(label<0,logits.shape[1]-1,np.searchsorted(evidence.ids,label))
        return torch.stack((torch.ones_like(top[:,0]),logits.softmax(1).amax(1),
                            (top[:,0]-top[:,1]).asinh(),(ids[:,0]!=torch.from_numpy(incumbent)).float()),1)


def roll(model,data,passes,scored=True,*,start=None,memory=None):
    b,x,h,_,_,_,noise,info=data
    shift=info.get('clutter_shift') if isinstance(info,dict) else None
    label=np.where(h.numpy()==12,-1,h.numpy())
    if start is not None:label=np.asarray(start)
    history=[label];scores=[score(b,noise,label,both=model.directional,clutter_shift=shift)];outputs=[]
    for _ in range(passes):
        logits=model(x,label,scores[-1],scored,memory=memory)
        if model.recurrent:memory=next_memory(logits,label,scores[-1])
        pred=logits.detach().argmax(1).numpy()
        label=np.where(pred==logits.shape[1]-1,-1,pred)
        outputs.append(logits);history.append(label)
        scores.append(score(b,noise,label,both=model.directional,clutter_shift=shift))
    return history,scores,outputs
