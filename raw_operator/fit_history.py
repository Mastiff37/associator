"""Learn whether each current KF score is trustworthy in its track's history."""
import torch
from torch import nn
from torch.nn import functional as F
from repair_curriculum import SparseRepair


class HistoryRepair(SparseRepair):
    def __init__(self):
        super().__init__(with_current_score=True)
        d=24
        self.history_token=nn.Sequential(nn.Linear(7,d),nn.GELU(),nn.Linear(d,d))
        self.history_attention=nn.MultiheadAttention(d,4,batch_first=True)
        self.history_edit=nn.Sequential(nn.Linear(2*d,40),nn.GELU(),nn.Linear(40,1))
        nn.init.zeros_(self.history_edit[-1].weight)
        nn.init.zeros_(self.history_edit[-1].bias)

    def forward(self,t,z,valid,hint,fit,fit_mask,k,current=None):
        base,edge=super().forward(t,z,valid,hint,fit,fit_mask,k,current)
        self_fit=F.pad(fit_mask,(0,1)).gather(1,hint[:,None]).squeeze(1)
        base_alternative=torch.ones_like(fit,dtype=torch.bool)
        active=F.one_hot(hint,k+1)[:,:k].any(0)
        base_alternative &= active[None]
        base_alternative &= hint[:,None]!=torch.arange(k,device=t.device)[None]
        alt=fit.masked_fill(~base_alternative,-1e4).max(1).values
        alt=torch.where(base_alternative.any(1),alt,torch.zeros_like(alt))
        this=base.gather(1,hint[:,None]).squeeze(1)
        delta=base.max(1).values-this
        tf=t/t.max().clamp_min(1.)
        inp=torch.stack((current,alt,self_fit.to(t.dtype),(hint==k).to(t.dtype),
                         tf,torch.log1p(t)/5.,delta),-1)
        z=self.history_token(inp)
        same=hint[:,None]==hint[None,:]
        context=self.history_attention(z[None],z[None],z[None],attn_mask=~same,need_weights=False)[0][0]
        change=self.history_edit(torch.cat((z,context),1))
        # Learned keep/edit evidence. Never alter the independent KF score,
        # never forbid track edits, and never hard-code a suspect score sign.
        return base+change*F.one_hot(hint,k+1),edge


class ShadowRepair(HistoryRepair):
    """Supplement the unchanged required score with one-omission evidence."""
    uses_shadow=True
    def __init__(self):
        super().__init__()
        self.shadow_track=nn.Sequential(nn.Linear(7,24),nn.GELU(),nn.Linear(24,1))
        self.shadow_clutter=nn.Sequential(nn.Linear(5,24),nn.GELU(),nn.Linear(24,1))
        for layer in (self.shadow_track[-1],self.shadow_clutter[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def forward(self,t,z,valid,hint,fit,fit_mask,k,current=None,shadow=None):
        logits,edge=super().forward(t,z,valid,hint,fit,fit_mask,k,current)
        # A neutral auxiliary score for current clutter, retaining the base 0.
        own=F.pad(shadow,(0,1)).gather(1,hint[:,None]).squeeze(1)
        current_error=current[:,None].expand(-1,k)
        shift=shadow-fit
        age=(t/t.amax().clamp_min(1.))[:,None].expand(-1,k)
        same=(hint[:,None]==torch.arange(k,device=t.device)[None]).to(t.dtype)
        pack=torch.stack((fit,shadow,shift,current_error,own[:,None].expand(-1,k),same,age),-1)
        delta=self.shadow_track(pack).squeeze(-1)
        active=F.one_hot(hint,k+1)[:,:k].any(0)
        best=shadow.masked_fill(~active[None],-1e4).max(1).values
        best=torch.where(active.any(),best,torch.zeros_like(best))
        cl=self.shadow_clutter(torch.stack((current,own,best,(hint==k).to(t.dtype),age[:,0]),-1))
        return logits+torch.cat((delta,cl),1),edge


class ReverseEvidenceRepair(ShadowRepair):
    """Learn from reverse-only evidence without changing the forward LLR."""
    uses_reverse = True

    def __init__(self):
        super().__init__()
        self.reverse_track = nn.Sequential(nn.Linear(7,32),nn.GELU(),nn.Linear(32,1))
        self.reverse_clutter = nn.Sequential(nn.Linear(4,24),nn.GELU(),nn.Linear(24,1))
        for layer in (self.reverse_track[-1], self.reverse_clutter[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,t,z,valid,hint,fit,fit_mask,k,current=None,shadow=None,reverse=None):
        logits,edge=super().forward(t,z,valid,hint,fit,fit_mask,k,current,shadow)
        reverse_fit, reverse_strong, reverse_own = reverse
        active = F.one_hot(hint,k+1)[:,:k].any(0)
        own = reverse_own[:,None].expand(-1,k)
        match = (hint[:,None]==torch.arange(k,device=t.device)[None]).to(t.dtype)
        z = torch.stack((reverse_fit, reverse_strong.to(t.dtype), own, fit, shadow,
                         match, fit_mask.to(t.dtype)),-1)
        tracks = self.reverse_track(z).squeeze(-1)
        strongest = reverse_fit.masked_fill(~active[None],-1e4).amax(1)
        strongest = torch.where(active.any(),strongest,torch.zeros_like(strongest))
        clutter = self.reverse_clutter(torch.stack((reverse_own,strongest,current,(hint==k).to(t.dtype)),-1))
        return logits+torch.cat((tracks,clutter),1),edge


class ContextualRepair(ReverseEvidenceRepair):
    """Learn past/future corroboration in raw tokens, separate from KF evidence."""
    uses_raw_context = True

    def __init__(self):
        super().__init__()
        d = 24
        self.raw_context_query = nn.Linear(40,d)
        self.raw_context_key = nn.Linear(40,d)
        self.raw_context_value = nn.Linear(40,d)
        self.raw_context_pair = nn.Sequential(nn.Linear(d+1,d),nn.GELU(),nn.Linear(d,d+1))
        self.raw_context_tracks = nn.Sequential(nn.Linear(2*d+9,40),nn.GELU(),nn.Linear(40,1))
        self.raw_context_clutter = nn.Sequential(nn.Linear(d+2,32),nn.GELU(),nn.Linear(32,1))
        for layer in (self.raw_context_tracks[-1],self.raw_context_clutter[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,t,z,valid,hint,fit,fit_mask,k,current=None,shadow=None,reverse=None):
        base,edge=super().forward(t,z,valid,hint,fit,fit_mask,k,current,shadow,reverse)
        x=.5*(self.embed(t,z,valid)+self.embed(t,-z,valid))
        q=self.raw_context_query(x)
        key=self.raw_context_key(x)
        val=self.raw_context_value(x)
        dt=t[:,None]-t[None,:]
        td=torch.sign(dt)*torch.log1p(dt.abs())
        pair=self.raw_context_pair(torch.cat((q[:,None]*key[None],td[...,None]),-1))
        salience=pair[...,0]
        payload=pair[...,1:]+val[None]
        labels=F.one_hot(hint,k+1)[:,:k].T.bool()
        active=labels.any(1)
        # Evaluate each proposed slot against separate learned summaries of
        # strictly earlier and strictly later reports in the current partition.
        has=[]
        sides=[]
        for keep in (dt>0,dt<0):
            include=keep[:,None]&labels[None]
            w=salience[:,None].masked_fill(~include,-1e4).softmax(-1)*include
            sides.append(torch.einsum('ikj,ijd->ikd',w,payload))
            has.append(include.any(-1).to(t.dtype))
        rv,rs,_=reverse
        proposed=(hint[:,None]==torch.arange(k,device=t.device)[None]).to(t.dtype)
        evidence=torch.stack((fit,fit_mask.to(t.dtype),shadow,rv,rs.to(t.dtype),proposed,
                              current[:,None].expand(-1,k),*has),-1)
        delta=self.raw_context_tracks(torch.cat((*sides,evidence),-1)).squeeze(-1)
        # Learned clutter alternative, separate from the unchanged current LLR.
        cl=self.raw_context_clutter(torch.cat((q,current[:,None],(hint==k).to(t.dtype)[:,None]),-1))
        delta=torch.where(active[None],delta,0.)
        return base+torch.cat((delta,cl),1),edge
