"""Learn evidence by predicting a held-out row from tentative track members."""
import torch
from torch import nn
from torch.nn import functional as F

from fit_history import ReverseEvidenceRepair


class PredictionRepair(ReverseEvidenceRepair):
    uses_prediction = True

    def __init__(self, *, isolate_raw_head=False, contrast_raw=False, trust_history=False):
        super().__init__()
        self.isolate_raw_head = isolate_raw_head
        self.contrast_raw = contrast_raw
        self.trust_history = trust_history
        d=24
        self.pred_query=nn.Sequential(nn.Linear(6,d), nn.GELU(), nn.Linear(d,d))
        self.pred_support=nn.Linear(40,d)
        self.pred_value=nn.Linear(40,d)
        self.pred_affinity=nn.Sequential(nn.Linear(d+1,d),nn.GELU(),nn.Linear(d,1))
        self.pred_decode=nn.Sequential(nn.Linear(2*d,32),nn.GELU(),nn.Linear(32,2))
        self.pred_evidence=nn.Sequential(nn.Linear(6,24),nn.GELU(),nn.Linear(24,1))
        if trust_history:
            self.pred_trust_pair=nn.Sequential(nn.Linear(d+1,d),nn.GELU(),nn.Linear(d,8))
            self.pred_trust=nn.Sequential(nn.Linear(d+9,24),nn.GELU(),nn.Linear(24,1))
            for p in self.pred_trust[-1].parameters():
                nn.init.zeros_(p)
        for p in self.pred_evidence[-1].parameters():
            nn.init.zeros_(p)

    def history_reliability(self,t,key,value,hint,k):
        """Per-support reliability; the held-out report cannot supply evidence."""
        n=len(t)
        dt=t[:,None]-t[None,:]
        td=torch.sign(dt)*torch.log1p(dt.abs())
        interaction=self.pred_trust_pair(torch.cat((key[:,None]*key[None],td[...,None]),-1))
        peers=(hint[:,None]==hint[None,:]) & (hint[:,None]<k)
        peers=peers & ~torch.eye(n,dtype=torch.bool,device=t.device)
        features=interaction*peers[...,None]
        total=features.sum(1)
        count=peers.sum(1)
        # Rows index the query to exclude, columns the tentative support.
        count_loo=count[None]-peers.T.to(count.dtype)
        mean_loo=(total[None]-features.transpose(0,1))/count_loo.clamp_min(1)[...,None]
        v=value[None].expand(n,-1,-1)
        context=torch.cat((v,mean_loo,torch.log1p(count_loo)[...,None]),-1)
        logits=self.pred_trust(context).squeeze(-1)
        complete=self.pred_trust(torch.cat((value,total/count.clamp_min(1)[:,None],
                                          torch.log1p(count)[:,None]),-1)).squeeze(-1)
        return logits,complete

    def predict_rows(self,t,z,valid,hint,k,*,return_trust=False):
        n,r,_=z.shape
        tx=torch.stack((t/50,torch.log1p(t)/5),-1)[:,None].expand(n,r,2)
        jac=z[...,1:]
        queries=self.pred_query(torch.stack((torch.cat((tx,jac),-1),torch.cat((tx,-jac),-1))))
        x=.5*(self.embed(t,z,valid)+self.embed(t,-z,valid))
        key=self.pred_support(x)
        value=self.pred_value(x)
        elapsed=t[:,None]-t[None,:]
        tau=(torch.sign(elapsed)*torch.log1p(elapsed.abs())).expand(2,r,n,n).transpose(1,2)[...,None]
        pair=queries[...,None,:]*key[None,None,None]
        scores=self.pred_affinity(torch.cat((pair,tau),-1)).squeeze(-1)
        trust=None
        if self.trust_history:
            reliability,trust=self.history_reliability(t,key,value,hint,k)
            scores=scores+F.logsigmoid(reliability)[None,:,None,:]
        occupied=F.one_hot(hint,k+1)[:,:k].T.bool()
        # Exclude the entire held-out report, including any sibling rows.
        # Independent support encodings mean no other report contains its z.
        keep=occupied[None]&~torch.eye(n,dtype=torch.bool,device=t.device)[:,None]
        w=scores[:,:,:,None,:].masked_fill(~keep[None,:,None],-1e4).softmax(-1)*keep[None,:,None]
        context=torch.einsum('sirkj,jd->sirkd',w,value)
        q=queries[:,:,:,None].expand_as(context)
        raw=self.pred_decode(torch.cat((context,q),-1))
        mean=(raw[0,...,0]-raw[1,...,0])*.5
        scale=F.softplus(raw[...,1].mean(0))+.003
        result=(mean,scale,keep.any(-1))
        return (*result,trust) if return_trust else result

    def forward(self,t,z,valid,hint,fit,fit_mask,k,current=None,shadow=None,reverse=None,
                return_prediction=False):
        base,edge=super().forward(t,z,valid,hint,fit,fit_mask,k,current,shadow,reverse)
        mean,scale,support,trust=self.predict_rows(t,z,valid,hint,k,return_trust=True)
        error=(mean-z[...,0,None]).abs()
        normalized=torch.log1p(error/scale)
        row_mask=valid[:,:,None]
        num=row_mask.sum(1).clamp_min(1)
        kf_a,kf_b=fit,reverse[0]
        if self.isolate_raw_head:
            kf_a,kf_b=torch.zeros_like(fit),torch.zeros_like(reverse[0])
        evidence=torch.stack(((normalized*row_mask).sum(1)/num,
                              (torch.log(scale)*row_mask).sum(1)/num,
                              (torch.log1p(error/.005)*row_mask).sum(1)/num,
                              support.to(t.dtype),kf_a,kf_b),-1)
        add=self.pred_evidence(evidence).squeeze(-1)*support
        logits=base+F.pad(add,(0,1))
        if return_prediction:
            raw_logits=F.pad(add.masked_fill(~support,-1e4),(0,1))
            return logits,edge,((mean,scale,support,raw_logits,trust) if self.trust_history else
                                (mean,scale,support,raw_logits) if self.contrast_raw else (mean,scale,support))
        return logits,edge


def prediction_loss(prediction,raw,target,k):
    """Only supervise true assignments with usable tentative supporting rows."""
    mean,scale,has=prediction[:3]
    _,z,valid=raw
    safe=target.clamp_max(k-1)
    idx=safe[:,None,None].expand(-1,z.shape[1],1)
    mu=mean.gather(2,idx).squeeze(2)
    sigma=scale.gather(2,idx).squeeze(2)
    allowed=(target<k)&has.gather(1,safe[:,None]).squeeze(1)
    mask=allowed[:,None]&valid
    nll=(mu-z[...,0]).abs()/sigma+torch.log(sigma)
    return (nll*mask).sum()/mask.sum().clamp_min(1)


def raw_assignment_loss(prediction,target,k):
    """Train raw candidate scores against true matches, wrong tracks and clutter."""
    _,_,has,raw_logits=prediction
    safe=target.clamp_max(k-1)
    real=(target<k)&has.gather(1,safe[:,None]).squeeze(1)
    clutter=(target==k)&has.any(1)
    loss=F.cross_entropy(raw_logits,target,reduction='none')
    # Equal aggregate weight to each kind of supervised decision, rather
    # than letting abundant real measurements drown out clutter.
    return ((loss*real).sum()/real.sum().clamp_min(1)
            +(loss*clutter).sum()/clutter.sum().clamp_min(1))*.5


def history_trust_loss(prediction,proposal,target,k):
    """Balance authentic and corrupted support labels, not measurement count."""
    trust=prediction[-1]
    assigned=proposal<k
    clean=(proposal==target)&assigned
    corrupt=(proposal!=target)&assigned
    risk=F.binary_cross_entropy_with_logits(trust,clean.to(trust.dtype),reduction='none')
    return .5*((risk*clean).sum()/clean.sum().clamp_min(1)+
               (risk*corrupt).sum()/corrupt.sum().clamp_min(1))
