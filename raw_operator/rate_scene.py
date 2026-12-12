"""Nested captures of identical vehicle motion at two realized reporting rates."""
import numpy as np
import torch
from core import Report, pack
from maneuver import GRID, MOTION, motion_and_views

DEV=24000000
TRAIN=30000000
PD=.90
OFFER_HZ=1.25
LOW_FRACTION=.65


def scene(seed, *, rich=True, clean=False, erased=False, metadata=False):
    _,states,ops=motion_and_views(seed)
    rng=np.random.default_rng(np.random.SeedSequence([seed,91283]))
    n=states.shape[1]
    # Anonymous rank-one operators are fixed in their own coordinate frames.
    k=int(rng.integers(2,min(4,len(ops))+1))
    ops=ops[rng.choice(len(ops),k,replace=False)]*rng.choice([-1,1],(k,1))
    period=k/OFFER_HZ
    names=rng.choice(12,n,replace=False)
    events=[];gaps=[];offered=np.zeros((k,n),int);eligible=offered.copy()
    for view,j in enumerate(ops):
        gap=rng.uniform(6,39);duration=rng.uniform(4,7)
        gaps.append([gap,gap+duration])
        phase=rng.uniform(0,period)
        for car in range(n):
            clk=np.arange(phase+rng.uniform(-.10,.10),50.,period)
            ts=np.rint((clk+rng.uniform(-.08,.08,len(clk)))/.25).astype(int)
            for tick in ts[(ts>=0)&(ts<200)]:
                tt=GRID[tick]
                offered[view,car]+=1
                if gap<=tt<gap+duration:continue
                eligible[view,car]+=1
                if rng.random()>=PD:continue
                z=j@states[tick,car,:4]+rng.normal(0,.004)
                events.append((Report(tt,np.array([z]),j[None]),car,view,rng.random()<LOW_FRACTION))
    # False alarm process is held fixed, including timestamps and values.
    for _ in range(int(rng.integers(4,13) if n else rng.integers(50,141))):
        v=int(rng.integers(k))
        events.append((Report(float(rng.choice(GRID[:-1])),rng.uniform(-1.25,1.25,1),ops[v,None]),-1,v,True))
    rng.shuffle(events)
    source=np.array([e[1] for e in events]);view=np.array([e[2] for e in events])
    low=np.array([e[3] for e in events]);real=source>=0
    y=np.full(len(events),12)
    if n:y[real]=names[source[real]]
    h=y.copy()
    if n and not clean:
        # Make common reports carry identical provisional memberships and
        # enforce the rounded 10% quota independently at each rate.
        low_ids=np.flatnonzero(real & low)
        protected=[rng.choice(np.flatnonzero((source==i)&low)) for i in range(n) if np.any((source==i)&low)]
        low_n=round(.1*len(low_ids));high_n=round(.1*real.sum())
        chosen=rng.choice(np.setdiff1d(low_ids,protected),low_n,replace=False)
        extra=rng.choice(np.flatnonzero(real & ~low),high_n-low_n,replace=False)
        h[np.r_[chosen,extra]]=12
        if n>1 and not erased:
            for i in np.r_[chosen[:low_n//2],extra[:high_n//2-low_n//2]]:
                h[i]=rng.choice(names[names!=y[i]])
    use=np.flatnonzero(np.ones(len(y),bool) if rich else low)
    reports=[events[i][0] for i in use]
    data=(reports,pack(reports),torch.from_numpy(h[use]),torch.from_numpy(y[use]),source[use],
          states,[np.full(1,.004) for i in use])
    info=dict(view=view[use],operators=ops,gaps=gaps,offered=offered,eligible=eligible,master_indices=use,
              pd=PD,period=period,low_fraction=LOW_FRACTION)
    return (*data,info) if metadata else data


def simulation(seed,clean,mixed,rich=True):
    b,x,h,y,src,states,noise=scene(seed,rich=rich,clean=clean,erased=not mixed)
    ix=np.array([round(r.time/.25) for r in b])
    xy=states[ix,src.clip(0),:2] if seed%4 else np.zeros((len(b),2))
    return b,x,h,y,src,xy,noise,MOTION
