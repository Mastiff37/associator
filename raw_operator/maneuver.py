"""A stochastic maneuver benchmark with the same physical prior for truth and evaluation."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from core import Report, pack
from matched_motion import Motion


@dataclass(frozen=True)
class VehicleMotion(Motion):
    tau: float = 7.
    acceleration_sigma: float = .0016

    @lru_cache(maxsize=512)
    def transition(self, dt):
        return super().transition(dt)

    def prior(self):
        return np.diag(np.repeat([.13**2+.075**2, .016**2, self.acceleration_sigma**2], 2))


MOTION = VehicleMotion()
GRID = np.arange(201)*.25
DEV = 16000000
EASY_DEV = 16100000
FINAL = 17000000
EASY_FINAL = 17100000
STREAM = 18000000


def motion_and_views(seed):
    rng=np.random.default_rng(seed)
    n=seed%4
    f,q=MOTION.transition(.25)
    shocks=rng.standard_normal((200,n,6)) @ np.linalg.cholesky(q).T
    states=np.empty((201,n,6))
    x=rng.standard_normal((n,6))*np.sqrt(np.diag(MOTION.prior()))
    x[:,:2]=rng.normal(0,.13,(1,2))+rng.normal(0,.075,(n,2))
    states[0]=x
    for i in range(200):
        x=x@f.T+shocks[i];states[i+1]=x

    # Report operators are anonymous and shared across vehicles. Each event
    # can contain a different number of scalar projections of position/velocity.
    ops=[]
    for view in range(rng.integers(3,7)):
        angle=rng.uniform(0,2*np.pi)
        j=np.r_[np.cos(angle),np.sin(angle),rng.normal(0,1.7,2)]
        ops.append(j)
    ops=np.stack(ops)
    return rng,states,ops


def scene(seed, *, clean=False, erased=False, metadata=False):
    rng,states,ops=motion_and_views(seed)
    n=seed%4
    total=int(rng.integers(80,136))
    clutter=total if not n else int(rng.integers(4,13))
    events=[];gaps=[]
    for car in range(n):
        num=(total-clutter)//n+int(car<(total-clutter)%n)
        gap=rng.uniform(7,36);length=rng.uniform(5,12)
        gaps.append((gap,gap+length))
        admissible=np.flatnonzero((GRID<gap)|(GRID>gap+length))
        ts=rng.choice(admissible,num,replace=False)
        events.extend((int(k),car) for k in ts)
    events.extend((int(k),-1) for k in rng.integers(0,len(GRID),clutter))
    rng.shuffle(events)
    reports=[];truth=[];noise=[]
    for k,car in events:
        rows=1+int(rng.random()<.26)
        j=ops[rng.choice(len(ops),rows,replace=False)]*rng.choice([-1,1],(rows,1))
        sigma=np.full(rows,.004)
        z=j@states[k,car,:4]+rng.normal(0,sigma) if car>=0 else rng.uniform(-1.25,1.25,rows)
        reports.append(Report(GRID[k],z,j));noise.append(sigma);truth.append(car)
    source=np.array(truth)
    names=rng.choice(12,n,replace=False)
    y=np.full(len(source),12)
    if n:y[source>=0]=names[source[source>=0]]
    h=y.copy()
    if n and not clean:
        real=np.flatnonzero(source>=0)
        keep=[rng.choice(np.flatnonzero(source==j)) for j in range(n)]
        bad=rng.choice(np.setdiff1d(real,keep),round(.1*len(real)),replace=False)
        h[bad]=12
        if n>1 and not erased:
            for i in bad[:len(bad)//2]:h[i]=rng.choice(names[names!=y[i]])
    data=reports,pack(reports),torch.from_numpy(h),torch.from_numpy(y),source,states,noise
    return (*data,dict(gaps=gaps,operators=ops)) if metadata else data
