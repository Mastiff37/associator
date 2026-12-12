"""Learn report competition from continuous raw operators, time and membership evidence."""
import torch
from torch import nn
from sensor_model import SensorReadout


class PeerReadout(SensorReadout):
    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        # Continuous attention to peers with different temporal and operator scales.
        self.log_temporal_scale=nn.Parameter(torch.tensor([2.4,0.,-.8]))
        self.log_operator_scale=nn.Parameter(torch.tensor([4.,1.,-2.]))
        self.temperature=nn.Parameter(torch.tensor(.7))
        self.peer_edge=nn.Sequential(nn.Linear(15,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))
        self.peer_null=nn.Sequential(nn.Linear(8,24),nn.SiLU(),nn.Linear(24,1))
        for net in (self.peer_edge,self.peer_null):
            nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)

    def forward(self,raw,previous):
        with torch.no_grad():
            logits,err,presence=super().forward(raw,previous)
        t,rows,mask=raw
        jac=rows[:,:,1:]*mask[:,:,None]
        gram=(jac.transpose(1,2)@jac)/mask.sum(1).clamp_min(1)[:,None,None]
        operators=gram.flatten(1)
        operators=operators/operators.norm(dim=1,keepdim=True).clamp_min(.01)
        distance=torch.cdist(operators,operators).square()
        dt=(t[:,None]-t[None,:]).abs()
        weights=(-(self.log_temporal_scale.exp()[:,None,None]*dt).square()-self.log_operator_scale.exp()[:,None,None]*distance).exp()
        weights=weights.masked_fill(torch.eye(len(t),dtype=torch.bool,device=t.device)[None],0)
        confidence=(logits/self.temperature.exp()).softmax(1)[:,:-1]
        score=(logits[:,:-1]-logits[:,-1:])/5
        live=previous[previous!=12].unique()
        same=nn.functional.pad((previous[:,None]==live).float(),(0,2))
        evidence=[score,confidence,torch.log1p(100*err),same]
        # Compare peer support for each candidate and each alternative. No
        # grouping, source ID, temporal gate or decoded peer labels enter here.
        for w in weights.unbind():
            mass=w.sum(1,keepdim=True)
            support=w@confidence
            evidence.extend((support, support/(mass+.05),torch.log1p(mass).expand_as(score)))
        top,idx=score.topk(2,dim=1)
        other=torch.where(torch.arange(score.size(1),device=t.device)==idx[:,:1],top[:,1:],top[:,:1])
        evidence.extend((score-other,(previous==12).float()[:,None].expand_as(score)))
        delta=self.peer_edge(torch.stack(evidence,-1)).squeeze(-1)
        null_inputs=torch.cat((top,evidence[4].gather(1,idx),evidence[7].gather(1,idx),delta.gather(1,idx)),1)
        return torch.cat((logits[:,:-1]+delta,logits[:,-1:]+self.peer_null(null_inputs)),1),err,presence
