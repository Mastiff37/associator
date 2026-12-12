"""Learned report-versus-clutter decision using whole-batch competing reports."""
import torch
from torch import nn
import torch.nn.functional as F


class ReportPresence(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_kernel=nn.Parameter(torch.tensor([2.5,3.]))
        self.read=nn.Sequential(nn.Linear(12,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,2))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self,base,raw,err,fit,ok,members):
        t,rows,valid=raw
        # J^T J ignores signed row orientation and row order. Peer attention
        # has no sensor index, hard time window or assignment/exclusion rule.
        j=rows[:,:,1:]*valid[:,:,None]
        descriptor=(j.transpose(1,2)@j).flatten(1)/valid.sum(1,keepdim=True).clamp_min(1)
        dt=(t[:,None]-t[None,:]).abs()
        dj=torch.cdist(descriptor,descriptor)
        rates=F.softplus(self.log_kernel)
        affinity=torch.exp(-rates[0]*torch.log1p(8*dt)-rates[1]*torch.log1p(8*dj))
        affinity=affinity.masked_fill(torch.eye(len(t),dtype=torch.bool,device=t.device),0.)
        weight=base[:,:-1].softmax(1)
        residual=torch.log1p(250*err)
        peer=affinity @ (weight*torch.exp(-residual))
        mass=affinity.sum(1)
        odds=base[:,:-1].logsumexp(1)-base[:,-1]
        avg=lambda a:(a*weight).sum(1)
        features=torch.stack((odds.asinh(),avg(residual),residual.amin(1),avg(fit),avg(ok),
                      avg(members),members.sum(1),weight.amax(1),avg(peer).log1p(),mass.log1p(),
                      avg(peer*residual).log1p(),avg(residual*members)),1)
        scale,delta=self.read(features).unbind(1)
        real_odds=2*scale.sigmoid()*odds+delta
        real=base[:,:-1].log_softmax(1)+F.logsigmoid(real_odds)[:,None]
        return torch.cat((real,F.logsigmoid(-real_odds)[:,None]),1)
