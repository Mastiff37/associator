"""General known linear measurement operators applied to hidden vehicle states."""
from pathlib import Path
import sys,importlib.util
import numpy as np
from core import Report
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'motion_family'))
spec=importlib.util.spec_from_file_location('underlying_motion',ROOT/'motion_family'/'simulator.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
from motion import simulate_motion

def generate(seed,n,motion='road',noise=.014,heterogeneous=False,structured=True,moving=False,return_sources=False,gap_stretch=1.):
    """Outputs reports, training-only labels/truth, and evaluation-only noise."""
    if not np.isfinite(gap_stretch) or gap_stretch<1:
        raise ValueError("gap_stretch must be finite and at least one")
    rng=np.random.default_rng(seed+573000)
    b,y,truth=base.simulate(seed,n,heldout=False,noise=.012,
                                  motion=simulate_motion if motion=='map_free' else None,
                                  stress=structured,gap_stretch=gap_stretch)
    tt,states,_=truth
    N=len(y)
    reports=[];sigmas=[]
    # Variable measurement sources per scene come from the event scheduler.
    # Operator type and row count are randomized independently of track/clutter.
    count=int(b.s.max())+1
    widths=rng.integers(1,4,size=count)
    kinds=rng.choice(3,size=count,p=[.33,.16,.51])
    kinds[0]=2
    if count>1:kinds[1]=0
    ops=[]
    for k,r in zip(kinds,widths):
        J=rng.normal(size=(r,4))
        if k==0:J[:,2:]=0.
        if k==1:J[:,:2]=0.
        J=J/np.linalg.norm(J,axis=1,keepdims=True)
        # Typical slower velocity magnitudes are accounted for in the
        # simulated measurement units, not by hidden model inputs.
        if k in (1,2):J[:,2:]*=rng.uniform(2,12,size=(r,1))
        ops.append(J)
    # Separate RNG preserves target states, detection events, clutter offsets
    # and measurement-noise draws under the fixed/moving intervention.
    changing={}
    if moving:
        change=np.random.default_rng(seed+717024)
        for sensor in range(count):
            idx=np.flatnonzero(b.s==sensor)
            stamps=b.t[idx]
            rate=change.uniform(.007,.028)*change.choice([-1.,1.])
            theta=rate*stamps+change.uniform(.11,.40)*np.sin(stamps/change.uniform(6.,19.))
            cos,sin=np.cos(theta),np.sin(theta)
            rot=np.stack((cos,-sin,sin,cos),axis=-1).reshape(-1,2,2)
            J=ops[sensor]
            moving_rows=np.concatenate((np.einsum('rc,ncd->nrd',J[:,:2],rot),
                                        np.einsum('rc,ncd->nrd',J[:,2:],rot)),axis=2)
            changing.update(zip(idx,moving_rows))
    scale=np.ones(count)
    if heterogeneous:
        scale[rng.integers(count)]*=rng.uniform(2.4,4.)
    sample=np.zeros((N,4))
    for k in np.unique(y[y>=0]):
        a=y==k
        sample[a]=np.column_stack([np.interp(b.t[a],tt,states[k,:,i]) for i in range(4)])
    # Background has both random state projections and displaced copies of
    # true states. Clutter receives no operator or report-width marker.
    noise_base=np.array([1.,1.,.10,.10])
    for i,(timestamp,s) in enumerate(zip(b.t,b.s)):
        j=changing[i] if moving else ops[s]
        x=sample[i]
        if y[i]<0:
            if structured and rng.random()<.32:
                near=state_sample(tt,states[rng.integers(len(states))],timestamp)
                x=near+rng.normal(0,noise_base*np.array([.22,.22,.18,.18]))
            else:
                x=rng.uniform(-1.7,1.7,4)*noise_base
        sigma=np.full(len(j),noise*scale[s])
        z=j@x+rng.normal(0,sigma)
        reports.append(Report(float(timestamp),z,j.copy()))
        sigmas.append(sigma)
    result=(reports,base.gap_labels(b.t,y),y,truth,sigmas)
    return (*result,b.s.copy()) if return_sources else result

def state_sample(t,x,stamp):
    return np.array([np.interp(stamp,t,x[:,j]) for j in range(x.shape[1])])
