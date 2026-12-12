"""One-pass membership calibration using a learned locally supported trajectory."""
import torch
from torch import nn
import torch.nn.functional as F

from maneuver_model import ManeuverReadout, RivalReadout


class LocalReadout(ManeuverReadout):
    def __init__(self):
        super().__init__()
        del self.log_frequency
        self.centers=nn.Parameter(torch.linspace(-1,1,8))
        self.log_width=nn.Parameter(torch.full((8,),-.95))
        self.deleted=True

    def time_features(self,t,u):
        span=t.max().clamp_min(1)
        delta=u-self.centers
        inv_var=(-2*self.log_width).exp()
        local=(-.5*delta.square()*inv_var).exp()
        pos=torch.cat((torch.ones_like(u),u,local),1)
        vel=torch.cat((torch.zeros_like(u),torch.ones_like(u),-local*delta*inv_var),1)*(2/span)
        eye=torch.eye(2,device=t.device,dtype=t.dtype)
        return torch.cat([(p[:,None,:,None]*eye[None,:,None,:]).flatten(2) for p in (pos,vel)],1)


class SensorReadout(RivalReadout):
    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        self.local=LocalReadout()
        self.calibrate=nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,1))
        self.abstain=nn.Sequential(nn.Linear(7,32),nn.SiLU(),nn.Linear(32,1))
        for net in (self.calibrate,self.abstain):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    def forward(self,raw,previous):
        with torch.no_grad():
            base,initial,_=super().forward(raw,previous)
        loc,err,presence=self.local(raw,previous)
        occ=(previous[:,None]==previous[previous!=12].unique()).to(base.dtype)
        same=F.pad(occ,(0,2))
        evidence=(base[:,:-1]-base[:,-1:])/5
        fit=(loc[:,:-1]-loc[:,-1:])/5
        prior_err=torch.log1p(100*initial)
        local_err=torch.log1p(100*err)
        support=torch.log1p(same.sum(0)).expand_as(same)/4
        alt,idx=evidence.topk(2,dim=1)
        # Every candidate sees its strongest distinct rival irrespective of label name.
        rival=torch.where(torch.arange(evidence.shape[1],device=evidence.device)==idx[:,:1],alt[:,1:],alt[:,:1])
        features=torch.stack((evidence,fit,prior_err,local_err,same,support,rival,evidence-rival),-1)
        score=base[:,:-1]+self.calibrate(features).squeeze(-1)
        reject_features=torch.cat((alt,local_err.gather(1,idx),prior_err.gather(1,idx),(previous==12).float()[:,None]),1)
        return torch.cat((score,base[:,-1:]+self.abstain(reject_features)),1),err,presence
