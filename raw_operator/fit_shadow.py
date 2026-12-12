"""Optional forward-only, one-omission predictive evidence for sparse repair.

Standard all-history LLR is not replaced. The auxiliary predictive density
marginalizes over an untouched filter and filters dropping one prior report.
All hypotheses predict before the tested time is assimilated.
"""
import numpy as np
from fit_evidence import motion_step


def one_omission(reports, noise, assignment, capacity, clutter_scale=1., clean_mass=.5):
    """Return N by K LLR. Pre-update hypothesis weights are uniform within the omission component."""
    n=len(reports)
    out=np.zeros((n,capacity))
    if not n:return out
    if not 0<clean_mass<1:raise ValueError('clean_mass needs to be strictly between zero and one')
    d=reports[0].J.shape[1]//2
    state_dim=2*d
    eye=np.eye(state_dim)
    prior=np.diag([2.]*d+[.04**2]*d)
    t=np.array([q.time for q in reports])
    order=t.argsort(kind='stable')
    groups=np.split(order,np.flatnonzero(np.diff(t[order])>0)+1)
    assignment=np.asarray(assignment)
    start=float(t[order[0]])
    stamps=t[[batch[0] for batch in groups]]
    motions=[motion_step(float(dt),eye) for dt in np.diff(stamps,prepend=start)]
    single=all(len(r.z)==1 for r in reports)
    if single:
        H=np.stack([r.J[0] for r in reports])
        z=np.array([r.z[0] for r in reports])
        R=np.array([float(u[0])**2 for u in noise])
    for k in np.unique(assignment[(assignment>=0)&(assignment<capacity)]):
        last=np.array([-np.inf])
        x=np.zeros((1,state_dim))
        V=prior[None].copy()
        for batch,(A,W) in zip(groups,motions):
            t0=t[batch[0]]
            if (t0-last[0])>30.:
                x=np.zeros((1,state_dim))
                V=prior[None].copy()
                last=np.array([-np.inf])
            else:
                x=x@A.T
                V=A@V@A.T+W
                stale=(t0-last)>30.
                x[stale]=0.; V[stale]=prior[None]
            for i in batch:
                if single:
                    h=H[i]
                    s=(V@h)@h+R[i]
                    r=z[i]-x@h
                    llr=-.5*(np.log(s)+r*r/s-2*np.log(clutter_scale)-z[i]**2/clutter_scale**2)
                else:
                    h=reports[i].J
                    v=reports[i].z
                    r=v-x@h.T
                    s=h@V@h.T+np.diag(np.asarray(noise[i])**2)
                    _,logdet=np.linalg.slogdet(s)
                    llr=-.5*(logdet+(r*np.linalg.solve(s,r[...,None])[...,0]).sum(-1)
                               -2*len(v)*np.log(clutter_scale)-v@v/clutter_scale**2)
                if len(llr)>1:
                    alt=np.logaddexp.reduce(llr[1:])-np.log(len(llr)-1)
                    out[i,k]=np.logaddexp(llr[0]+np.log(clean_mass),alt+np.log1p(-clean_mass))
                else:out[i,k]=llr[0]
            for i in batch:
                if assignment[i]!=k:continue
                # One new shadow skips this update; older shadows assimilate.
                x0=x[:1].copy();V0=V[:1].copy();last0=last[:1].copy()
                if single:
                    h=H[i]
                    vh=V@h
                    s=vh@h+R[i]
                    gain=vh/s[:,None]
                    x=x+gain*(z[i]-x@h)[:,None]
                    V=V-vh[:,:,None]*vh[:,None,:]/s[:,None,None]
                else:
                    h=reports[i].J
                    v=reports[i].z
                    Rm=np.diag(np.asarray(noise[i])**2)
                    jv=h@V
                    s=jv@h.T+Rm
                    K=np.linalg.solve(s,jv).transpose(0,2,1)
                    x=x+(K@(v-x@h.T)[...,None])[...,0]
                    a=eye-K@h
                    V=a@V@a.transpose(0,2,1)+K@Rm@K.transpose(0,2,1)
                x=np.concatenate((x,x0))
                V=np.concatenate((V,V0))
                last=np.concatenate((np.full(len(last),t0),last0))
    return out
