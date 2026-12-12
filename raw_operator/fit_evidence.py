"""Optional independent Kalman predictive evidence, not the raw initializer."""
from functools import lru_cache
import numpy as np


def motion_step(dt, eye):
    """Constant-velocity transition and process covariance."""
    dim=eye.shape[0]; d=dim//2
    idx=np.arange(d)
    f=eye.copy()
    f[idx,d+idx]=dt
    w=np.zeros_like(eye)
    w[idx,idx]=dt**3/3
    w[idx,d+idx]=w[d+idx,idx]=dt**2/2
    w[d+idx,d+idx]=dt
    w*=2.e-5
    return f,w


@lru_cache(maxsize=2048)
def marginal_covariance(motion, t):
    f, q = motion.transition(t)
    return f @ motion.prior() @ f.T + q


@lru_cache(maxsize=8192)
def earlier_given_later(motion, earlier, later):
    """Unconditional Gaussian reverse kernel using only positive forward time."""
    f, q = motion.transition(later-earlier)
    p = marginal_covariance(motion, earlier)
    cross = p @ f.T
    a = np.linalg.solve(marginal_covariance(motion, later), cross.T).T
    prior_residual = np.eye(len(p)) - a @ f
    w = prior_residual @ p @ prior_residual.T + a @ q @ a.T
    return a, w


def predictive_llr(reports, noise, assignment, capacity, clutter_scale=1.0, *, dense=False, contamination=0., return_uncertainty=False, motion=None, history_support=False, future=False, prediction_states=None):
    """Scores relative to fixed zero-mean Gaussian clutter in normalized z units.

    The default uses strictly earlier reports; future=True uses strictly later reports.
    Missing histories are represented by a separate availability mask, not by
    an artificial bad score. No assigned observation scores itself.
    With dense=True, use the fixed broad prior when history is thin.
    Availability still records strength of the history, not score existence.
    With motion and history_support=True, a fixed state prior at time zero
    is propagated with that motion's F/Q. Support means at least one strictly
    earlier assigned report; the whole equal-time block is excluded.
    """
    if not 0. <= contamination < 1.: raise ValueError("contamination must lie in [0, 1)")
    log_prior_odds=np.log(contamination)-np.log1p(-contamination) if contamination else None
    n=len(reports)
    out=np.zeros((n,capacity))
    eligible=np.zeros((n,capacity),dtype=bool)
    uncertainty=np.zeros_like(out) if return_uncertainty else None
    if not n:return (out,eligible,uncertainty) if return_uncertainty else (out,eligible)
    dim=reports[0].J.shape[1]; d=dim//2
    t=np.array([r.time for r in reports])
    order=np.argsort(t,kind='stable')
    bins=np.split(order,np.flatnonzero(np.diff(t[order])>0)+1)
    if future:
        if motion is None:raise ValueError("Future evidence requires a generative motion model")
        bins=bins[::-1]
    obs_dim=dim
    if motion is not None: dim=len(motion.prior())
    eye=np.eye(dim)
    x=np.zeros((capacity,dim))
    prior=np.diag([2.]*d+[.04**2]*d)
    if motion is not None: prior=motion.prior()
    if future:prior=marginal_covariance(motion,float(t.max()))
    P=np.tile(prior,(capacity,1,1))
    counts=np.zeros(capacity,int)
    active=np.isin(np.arange(capacity),assignment)
    active_ids=np.flatnonzero(active)
    scalar=all(len(report.z)==1 for report in reports)
    if scalar:
        H=np.stack([q.J[0] for q in reports])
        if dim!=obs_dim: H=np.pad(H,((0,0),(0,dim-obs_dim)))
        zscalar=np.array([q.z[0] for q in reports])
        Vobs=np.array([float(row[0])**2 for row in noise])
    log_ref=2*np.log(clutter_scale)
    ref_var=clutter_scale**2
    last=np.full(capacity,-np.inf)
    prev=float(t[order[0]]) if motion is None else 0.
    if future:prev=float(t.max())
    for batch in bins:
        now=float(t[batch[0]])
        dt=now-prev
        if future:f,w=earlier_given_later(motion,now,prev)
        else:f,w=motion_step(dt,eye) if motion is None else motion.transition(dt)
        x=x@f.T
        P=f@P@f.T+w
        if prediction_states is not None:prediction_states[now]=(x.copy(),P.copy())
        stale=(t[batch[0]]-last)>30.
        if motion is None:
            counts[stale]=0; x[stale]=0.; P[stale]=prior
        # Each report in the entire equal-time group is scored before any
        # update, so changing order at tied times cannot leak its own z.
        use=(counts>=4)&(np.trace(P[:,:d,:d],axis1=1,axis2=2)<.10**2)
        if history_support: use=counts>0
        score_ids=active_ids if dense else np.flatnonzero(use)
        for i in batch:
            if scalar:
                h=H[i]; zi=zscalar[i]
                variances=(P[score_ids]@h)@h+Vobs[i]
                residuals=zi-x[score_ids]@h
                out[i,score_ids]=-.5*(np.log(variances)+residuals**2/variances-log_ref-zi**2/ref_var)
                eligible[i,score_ids]=use[score_ids]
                if return_uncertainty: uncertainty[i,score_ids]=np.log(variances/Vobs[i])
                continue
            j=reports[i].J; z=reports[i].z
            if dim!=obs_dim: j=np.pad(j,((0,0),(0,dim-obs_dim)))
            R=np.diag(np.asarray(noise[i])**2)
            for k in score_ids:
                v=z-j@x[k]
                S=j@P[k]@j.T+R
                _,logdet=np.linalg.slogdet(S)
                # Terms k*log(2*pi) cancel between the two densities.
                out[i,k]=-.5*(logdet+v@np.linalg.solve(S,v)
                             -2*len(z)*np.log(clutter_scale)-z@z/clutter_scale**2)
                eligible[i,k]=use[k]
                if return_uncertainty: uncertainty[i,k]=(logdet-2*np.log(noise[i]).sum())/len(z)
        for i in batch:
            k=int(assignment[i])
            if not 0<=k<capacity:continue
            j=reports[i].J; z=reports[i].z
            if dim!=obs_dim: j=np.pad(j,((0,0),(0,dim-obs_dim)))
            R=np.diag(np.asarray(noise[i])**2)
            jp=j@P[k]; S=jp@j.T+R
            K=np.linalg.solve(S,jp).T
            resid=z-j@x[k]
            delta=K@resid
            a=eye-K@j
            conditional=a@P[k]@a.T+K@R@K.T
            if contamination:
                # An assigned report is either Gaussian target evidence or
                # independent clutter. Moment-match the posterior mixture.
                _,logdet=np.linalg.slogdet(S)
                llr=-.5*(logdet+resid@np.linalg.solve(S,resid)-len(z)*log_ref-z@z/ref_var)
                inlier=np.exp(-np.logaddexp(0.,log_prior_odds-llr))
                P[k]=inlier*conditional+(1.-inlier)*P[k]+inlier*(1.-inlier)*np.outer(delta,delta)
                x[k]+=inlier*delta
            else:
                P[k]=conditional
                x[k]+=delta
            counts[k]+=1
            last[k]=t[i]
        prev=float(t[batch[0]])
    return (out,eligible,uncertainty) if return_uncertainty else (out,eligible)



def assignment_scores(reports, noise, assignment, capacity, *, contamination=0., return_uncertainty=False):
    """Return one signed LLR for every current label, plus candidate evidence."""
    assignment=np.asarray(assignment)
    result=predictive_llr(reports,noise,assignment,capacity,dense=True,contamination=contamination,return_uncertainty=return_uncertainty)
    matrix,strong=result[:2]
    picked=np.zeros(len(assignment))
    assigned=(assignment>=0)&(assignment<capacity)
    picked[assigned]=matrix[np.flatnonzero(assigned),assignment[assigned]]
    return (picked,matrix,strong,*result[2:])


def reverse_assignment_scores(reports, noise, assignment, capacity, *, contamination=0., return_uncertainty=False):
    """Supplemental score using strictly later observations, never the test row."""
    from core import Report
    # Under tau = -time, velocity changes sign. Keep z invariant by applying
    # that same change of coordinates to the velocity columns of each J.
    reversed_reports = []
    for report in reports:
        jac = np.array(report.J, copy=True)
        jac[:, jac.shape[1]//2:] *= -1
        reversed_reports.append(Report(-report.time, report.z, jac))
    return assignment_scores(reversed_reports, noise, assignment, capacity,contamination=contamination,return_uncertainty=return_uncertainty)
