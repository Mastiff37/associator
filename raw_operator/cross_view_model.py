"""Learn to predict a raw measurement from complementary operators across the batch."""
import torch
import torch.nn.functional as F
from torch import nn
from peer_model import PeerReadout


class CrossViewReadout(PeerReadout):
    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        self.kernel=nn.Parameter(torch.tensor(3.))
        self.floor_logit=nn.Parameter(torch.tensor(-6.))
        self.log_precision=nn.Parameter(torch.tensor([-6.,-5.]+[-2.]*8).repeat_interleave(2))
        self.prior_logit=nn.Parameter(torch.tensor(-4.))
        self.cross_edge=nn.Sequential(nn.Linear(10,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))
        self.cross_null=nn.Sequential(nn.Linear(6,24),nn.SiLU(),nn.Linear(24,1))
        for net in (self.cross_edge,self.cross_null):
            nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)

    def forward(self,raw,previous):
        with torch.no_grad():
            base,old_err,presence=super().forward(raw,previous)
            t,rows,mask=raw
            j=rows[:,:,1:]*mask[:,:,None]
            z=rows[:,:,0]*mask
            u=(2*t/t.max().clamp_min(1)-1)[:,None]
            design=j@self.local.time_features(t,u)
            gram=(j.transpose(1,2)@j).flatten(1)
            unit=F.normalize(gram,dim=1)
            # Memoize identical queries into a continuous kernel. Replacing
            # basis_points with unit and idx with arange(N) gives the same fits.
            basis_points,idx=torch.unique(unit,dim=0,return_inverse=True)
            distance=torch.cdist(basis_points,unit).square()
            same=F.pad((previous[:,None]==previous[previous!=12].unique()).float(),(0,2))
            prob=base.softmax(1)[:,:-1]
        floor=self.floor_logit.sigmoid()
        weight=floor+(1-floor)*(-torch.expm1(-self.kernel.exp()*distance))
        mix=self.prior_logit.sigmoid()
        support=(1-mix)*prob+mix*same
        # Each candidate has a single learned trajectory conditional on a query
        # operator. Squared memberships reduce support from ambiguous reports.
        w=weight[:,None,:]*support.T.square()[None]
        outer=design.transpose(1,2)@design
        rhs=(design.transpose(1,2)@z[:,:,None]).squeeze(-1)
        precision=torch.diag(self.log_precision.double().exp())
        normal=(w.double()@outer.flatten(1).double()).reshape(*w.shape[:2],*outer.shape[-2:])+precision
        inv=torch.linalg.inv(normal)
        coeff=(inv@(w.double()@rhs.double()).unsqueeze(-1)).squeeze(-1).float()
        pred=(design@coeff[idx].transpose(1,2)).transpose(1,2)
        error=((pred-z[:,None]).abs()*mask[:,None]).sum(-1)/mask.sum(-1)[:,None]
        variance=torch.einsum('nrd,nkde,nre->nkr',design,inv[idx].float(),design)
        uncertainty=(variance.clamp_min(0)*mask[:,None]).sum(-1)/mask.sum(-1)[:,None]
        raw_err=torch.log1p(200*error)
        std_err=torch.log1p(200*error/(1+uncertainty).sqrt())
        score=(base[:,:-1]-base[:,-1:])/5
        best,ids=score.topk(2,dim=1)
        other=torch.where(torch.arange(score.shape[1],device=t.device)==ids[:,:1],best[:,1:],best[:,:1])
        features=torch.stack((score,score-other,raw_err,std_err,torch.log1p(uncertainty),torch.log1p(100*old_err),
                  same,prob,torch.log1p(w.sum(-1)[idx]),(previous==12).float()[:,None].expand_as(score)),-1)
        adjustment=self.cross_edge(features).squeeze(-1)
        reject=self.cross_null(torch.cat((best,std_err.gather(1,ids),adjustment.gather(1,ids)),1))
        return torch.cat((base[:,:-1]+adjustment,base[:,-1:]+reject),1),old_err,presence
