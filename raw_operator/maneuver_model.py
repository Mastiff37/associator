"""Neural continuous position trajectories with velocity tied to their time derivative."""
import torch
from torch import nn
from batch_trajectory import PresenceReadout


class ManeuverReadout(PresenceReadout):
    def __init__(self):
        super().__init__()
        del self.time_basis
        self.log_frequency=nn.Parameter(torch.tensor([1.3,2.7,4.3,6.3]).log())
        self.reject=nn.Sequential(nn.Linear(5,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.reject[-1].weight);nn.init.zeros_(self.reject[-1].bias)

    def time_features(self,t,u):
        freq=self.log_frequency.exp()
        w=u*freq
        phi=torch.cat((torch.ones_like(u),u,w.cos(),w.sin()),1)
        rate=torch.cat((torch.zeros_like(u),torch.ones_like(u),-freq*w.sin(),freq*w.cos()),1)
        rate=rate*(2/t.max().clamp_min(1))
        eye=torch.eye(2,device=t.device,dtype=t.dtype)
        position=(phi[:,None,:,None]*eye[None,:,None,:]).flatten(2)
        velocity=(rate[:,None,:,None]*eye[None,:,None,:]).flatten(2)
        return torch.cat((position,velocity),1)

    def measurement_design(self,basis,jac):
        return jac @ basis

    def difference(self,basis,coefficients,z,jac):
        pred=(jac@basis)@coefficients.flatten(1).T
        return z[:,None,:]-pred.transpose(1,2)

    def forward(self,raw,previous):
        logits,error,presence=super().forward(raw,previous)
        real=logits[:,:-1];scores,ids=real.topk(2,dim=1)
        rivals=torch.log1p(self.log_scale.exp()*error.gather(1,ids))
        feats=torch.cat((scores-logits[:,-1:],rivals,(previous==12).to(real.dtype)[:,None]),1)
        return torch.cat((real,logits[:,-1:]+self.reject(feats)),1),error,presence


class RivalReadout(nn.Module):
    """Train a shared decision on independent learned curve descriptions.

    The additional view omits a report's linear readout block when assessing
    each layer's residual. All experts share the original provisional labels.
    """
    def __init__(self):
        super().__init__()
        self.easy=PresenceReadout()
        self.moving=ManeuverReadout()
        self.omitted=ManeuverReadout()
        self.omitted.deleted=True
        self.edge=nn.Sequential(nn.Linear(10,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.out=nn.Linear(64,1)
        self.null=nn.Sequential(nn.Linear(32,24),nn.SiLU(),nn.Linear(24,1))
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.null[-1].weight);nn.init.zeros_(self.null[-1].bias)
        for expert in (self.easy,self.moving,self.omitted):
            expert.requires_grad_(False)

    def forward(self,raw,previous):
        with torch.no_grad():
            easy=self.easy(raw,previous)
            full=self.moving(raw,previous)
            loo=self.omitted(raw,previous)
            live=previous[previous!=12].unique()
            same=torch.nn.functional.pad((previous[:,None]==live).float(),(0,2))
            inputs=[]
            for logits,error,_ in (easy,full,loo):
                inputs+= [(logits[:,:-1]-logits[:,-1:])/5,torch.log1p(100*error)]
            inputs += [same, (previous==12).float()[:,None].expand_as(same),
                       torch.log1p(same.sum(0))[None,:].expand_as(same)/4,
                       (raw[0]/raw[0].max().clamp_min(1))[:,None].expand_as(same)]
        enc=self.edge(torch.stack(inputs,-1))
        context=enc.amax(1,keepdim=True)
        delta=self.out(torch.cat((enc,context.expand_as(enc)),-1)).squeeze(-1)
        scores=full[0][:,:-1]+delta
        clutter=full[0][:,-1:]+self.null(context[:,0])
        return torch.cat((scores,clutter),1),full[1],full[2]

    def predict_partition(self,raw,previous):
        l=self(raw,previous)[0];p=l.argmax(1)
        return p.masked_fill(p==l.shape[1]-1,-1)
