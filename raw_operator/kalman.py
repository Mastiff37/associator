"""General linear observation KF, used only for offline evaluation."""
import numpy as np

def apply(reports,noise,labels,*,return_rts=False,motion=None):
    """Forward KF; optionally return an RTS state estimate on the same runs.

    The original tuple and readiness gate remain unchanged. Smoothing only
    conditions each already-assigned group on its later reports.
    """
    n=len(reports); fd=reports[0].J.shape[1] if n else 4; d=fd//2
    state_dim=fd if motion is None else len(motion.prior())
    out=np.full((n,state_dim),np.nan)
    used=np.zeros(n,bool);jump=np.zeros(n)
    rts=np.full_like(out,np.nan) if return_rts else None
    I=np.eye(state_dim); pos=np.eye(d)
    t=np.asarray([r.time for r in reports])
    for k in np.unique(labels[labels>=0]):
        q=np.flatnonzero(labels==k);q=q[np.argsort(t[q],kind='stable')]
        for run in np.split(q,np.flatnonzero(np.diff(t[q])>30)+1):
            x=np.zeros(state_dim)
            p=np.diag([2.]*d+[.04**2]*d)
            if motion is not None: p=motion.prior()
            last=t[run[0]] if motion is None else 0.
            if return_rts: saved=[]
            for num,l in enumerate(run):
                dt=t[l]-last
                if motion is None:
                    f=I.copy();f[:d,d:]=dt*pos
                    W=np.kron([[dt**3/3,dt**2/2],[dt**2/2,dt]],pos)*2.e-5
                else:
                    f,W=motion.transition(dt)
                j=reports[l].J; z=reports[l].z
                if state_dim!=fd: j=np.pad(j,((0,0),(0,state_dim-fd)))
                x=f@x;p=f@p@f.T+W
                if return_rts: forecast=(x.copy(),p.copy(),f)
                r=np.diag(noise[l]**2)
                jp=j@p;cov=jp@j.T+r
                gain=np.linalg.solve(cov,jp).T
                dx=gain@(z-j@x)
                x=x+dx;a=I-gain@j;p=a@p@a.T+gain@r@gain.T
                out[l]=x
                used[l]=(num>=3 and np.trace(p[:d,:d]) < .10**2)
                jump[l]=np.linalg.norm(dx[:d])
                last=t[l]
                if return_rts: saved.append((*forecast,p.copy()))
            if return_rts:
                rts[run[-1]]=out[run[-1]]
                for i in range(len(run)-2,-1,-1):
                    x_next,p_next,f_next,_=saved[i+1]
                    c=np.linalg.solve(p_next,f_next@saved[i][3]).T
                    rts[run[i]]=out[run[i]]+c@(rts[run[i+1]]-x_next)
    return (out,used,jump,rts) if return_rts else (out,used,jump)

def reference(reports,source,truth):
    tt,x,_=truth
    tp=np.full((len(source),2),np.nan)
    t=np.array([r.time for r in reports])
    for k in np.unique(source[source>=0]):
        m=source==k
        tp[m]=np.column_stack([np.interp(t[m],tt,x[k,:,d]) for d in range(2)])
    return tp
