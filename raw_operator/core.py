"""Raw (time, z, J) report representation. No measurement-type or sensor IDs."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
import math

@dataclass
class Report:
    time: float
    z: np.ndarray
    J: np.ndarray

def pack(reports,state_dim=4):
    """Convert ragged rows to padded raw values plus a mask. Preserve report order."""
    n=len(reports)
    sizes=[np.asarray(r.z).size for r in reports]
    m=max(sizes,default=0)
    t=np.empty(n,np.float32)
    raw=np.zeros((n,m,state_dim+1),np.float32)
    seen=np.zeros((n,m),bool)
    for j,(report,k) in enumerate(zip(reports,sizes)):
        z=np.asarray(report.z)
        J=np.asarray(report.J)
        if z.shape!=(k,) or J.shape!=(k,state_dim) or k==0:
            raise ValueError('Each report must have z [rows], J [rows, state_dim], and at least one row')
        if not (np.isfinite(report.time) and np.isfinite(z).all() and np.isfinite(J).all()):
            raise ValueError('Inputs must be finite')
        t[j]=report.time
        raw[j,:k,0]=z
        raw[j,:k,1:]=J
        seen[j,:k]=True
    if n:
        # Subtract in double precision before the float32 embedding; supports
        # wall-clock absolute timestamps without losing relative seconds.
        times=np.asarray([r.time for r in reports],np.float64)
        t=(times-times.min()).astype(np.float32)
    return tuple(map(torch.from_numpy,(t,raw,seen)))

class ReportEncoder(nn.Module):
    """Permutation-invariant learned pooling of an arbitrary set of rows."""
    def __init__(self,state_dim=4,width=64):
        super().__init__()
        self.row=nn.Sequential(nn.Linear(state_dim+1,width),nn.GELU(),
                               nn.Linear(width,width),nn.LayerNorm(width))
        self.score=nn.Linear(width,4)
        self.out=nn.Sequential(nn.Linear(5*width+5,width*2),nn.GELU(),nn.Linear(width*2,width),nn.LayerNorm(width))
    def forward(self,t,v,mask):
        h=self.row(v)
        a=self.score(h).masked_fill(~mask[...,None],-1.e4).softmax(1)
        p=torch.einsum('nrk,nrd->nkd',a,h).flatten(1)
        q=h.masked_fill(~mask[...,None],-1.e4).amax(1)
        span=t.amax().clamp_min(1.)
        dt=torch.stack((t/span,torch.log1p(t)/6,torch.log1p(span).expand_as(t)/6,
                        torch.log1p(mask.sum(1))/3,torch.sin(t/24)),dim=1)
        return self.out(torch.cat([p,q,dt],-1))

class RawPartition(nn.Module):
    """Soft report-to-slot memberships; single final argmax is the only decode."""
    def __init__(self,state_dim=4,width=64,neighborhood=False):
        super().__init__()
        self.neighborhood=bool(neighborhood)
        self.embed=ReportEncoder(state_dim,width)
        self.width=width
        self.anchor=nn.Sequential(nn.Linear(3,width),nn.GELU(),nn.Linear(width,width))
        self.seats=nn.Parameter(torch.randn(10,width)*.18)
        self.read=nn.MultiheadAttention(width,4,batch_first=True)
        self.propose=nn.MultiheadAttention(width,4,batch_first=True)
        self.mix=nn.MultiheadAttention(width,4,batch_first=True)
        self.return_info=nn.MultiheadAttention(width,4,batch_first=True)
        self.norm=nn.LayerNorm(width)
        self.key=nn.Linear(width,width)
        self.query=nn.Linear(width,width)
        self.clutter=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,1))
        self.log_scale=nn.Parameter(torch.tensor(1.2))
        if self.neighborhood:
            self.local=nn.ModuleList([nn.MultiheadAttention(width,4,batch_first=True) for _ in range(2)])
            self.local_norm=nn.ModuleList([nn.LayerNorm(width) for _ in self.local])
            self.local_time=nn.Parameter(torch.tensor([-.20,-.045]))
    def context(self,t,h):
        # Time order only bounds attention compute; no block produces a
        # group or track label. All track queries still see the full scene.
        order=t.argsort(stable=True)
        if bool((t[order][1:]==t[order][:-1]).any()):
            # Canonicalize equal-time ties for an unordered report input.
            # Identical embeddings are interchangeable.
            key=h.detach().cpu().numpy()
            tsort=t.detach().cpu().numpy()
            order=torch.as_tensor(np.lexsort((*key.T,tsort)),device=t.device)
        ho=h[order];ts=t[order]
        for k,(layer,norm) in enumerate(zip(self.local,self.local_norm)):
            updated=[]
            for i in range(0,len(t),96):
                l=max(0,i-88);r=min(len(t),i+96+88)
                q=ho[i:i+96];v=ho[l:r]
                gap=(ts[i:i+96,None]-ts[None,l:r]).abs()
                soft=self.local_time[k].clamp(max=0)*torch.log1p(gap)
                updated.append(norm(q+layer(q[None],v[None],v[None],attn_mask=soft,
                                              need_weights=False)[0][0]))
            ho=torch.cat(updated,dim=0)
        return ho[order.argsort()]
    def forward(self,t,zj,valid):
        if not len(t):return torch.empty((0,1),device=t.device)
        h=self.embed(t,zj,valid)
        if self.neighborhood:h=self.context(t,h)
        return self.partition(t,h)
    def track_scores(self,h,q,dt,bias):
        return self.log_scale.exp().clamp(max=12)*(self.key(h)@self.query(q).T)/math.sqrt(self.width)+bias
    def partition(self,t,h):
        bins=max(4,math.ceil(len(t)/170))
        u=(torch.arange(bins,dtype=t.dtype,device=t.device)+.5)/bins
        tau=t/t.amax().clamp_min(1)
        anchor=self.anchor(torch.stack((u,torch.sin(u*2*math.pi),torch.cos(u*2*math.pi)),1))
        q=(anchor[:,None,:]+self.seats[None,:,:]).reshape(-1,self.width)
        dt=(tau[:,None]-torch.repeat_interleave(u,len(self.seats))[None,:])*bins
        # Only a soft temporal positional prior; no geometry or linkage rule.
        bias=-.25*dt.square().clamp(max=48)
        q=self.norm(q+self.read(q[None],h[None],h[None],attn_mask=bias.T,need_weights=False)[0][0])
        q=self.norm(q+self.mix(q[None],q[None],q[None],need_weights=False)[0][0])
        h=self.norm(h+self.return_info(h[None],q[None],q[None],attn_mask=bias,need_weights=False)[0][0])
        q=self.norm(q+self.propose(q[None],h[None],h[None],attn_mask=bias.T,need_weights=False)[0][0])
        score=self.track_scores(h,q,dt,bias)
        return torch.cat((score,self.clutter(h)),dim=-1)

def decode(logits):
    p=logits.argmax(1)
    return torch.where(p==logits.shape[1]-1,-1,p)

class RawAssociator:
    """Load a pure learned checkpoint; accepts Report instances or raw triples."""
    def __init__(self,weight=None,state_dim=4,clutter_offset=0.):
        from pathlib import Path
        path=Path(weight) if weight is not None else Path(__file__).with_name('global1500.pt')
        ck=torch.load(path,map_location='cpu',weights_only=True)
        self.state_dim=int(ck.get('state_dim',state_dim))
        self.clutter_offset=float(clutter_offset)
        if ck.get('variant')=='temporal_query':
            from temporal_query import TemporalRelation
            self.net=TemporalRelation(self.state_dim).eval()
        elif ck.get('variant') in ('supervised','unsupervised','supervised_signed','supervised_multi'):
            from relation import RelationPartition
            self.net=RelationPartition(self.state_dim,multiscale=ck['variant'].endswith('multi')).eval()
        else:
            self.net=RawPartition(self.state_dim,neighborhood=ck.get('neighborhood',False)).eval()
        self.net.load_state_dict(ck['model'])
    def __call__(self,reports):
        reports=[r if isinstance(r,Report) else Report(*r) for r in reports]
        if not reports:return np.empty(0,dtype=int)
        with torch.inference_mode():
            logits=self.net(*pack(reports,self.state_dim))
            logits[:,-1]+=self.clutter_offset
            return decode(logits).numpy()
