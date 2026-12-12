"""Fresh rich captures with an explicit budget of three different initial mistakes."""
import numpy as np
import torch
from core import Report, pack
from fit_evidence import marginal_covariance
from maneuver import MOTION, GRID
from sensor_scene import independent_scene, stream

GLINT_SIGMA=.018
NULL=12


def clutter_shift(reports):
    """log N(z;0,1) minus the population mixture log density; uses only t,z,J."""
    if not reports:return np.empty(0)
    t=np.array([r.time for r in reports]);unique,inv=np.unique(t,return_inverse=True)
    cov=np.stack([marginal_covariance(MOTION,float(ti))[:4,:4] for ti in unique])[inv]
    j=np.stack([r.J[0] for r in reports])
    var=np.einsum('ni,nij,nj->n',j,cov,j)+GLINT_SIGMA**2
    z=np.array([r.z.item() for r in reports])
    broad=-.5*z*z
    near=-.5*(np.log(var)+z*z/var)
    return broad-(np.logaddexp(broad,near)-np.log(2.))


def scene(seed,fraction,measurement_sd=.004):
    if not 0<=fraction<=.15:raise ValueError('Three-way capture supports corruption up to 15%')
    b,_,_,y,src,truth,_,old=independent_scene(seed,clean=True,gaussian_clutter=True,measurement_sd=measurement_sd)
    n=truth.shape[1];true=np.flatnonzero(src>=0);ntrue=len(true)
    names=[int(y[np.flatnonzero(src==car)[0]]) for car in range(n)]
    gen=stream(seed,31)
    events=[(b[i],int(src[i]),int(old['view'][i]),'real',-1) for i in true]
    ops=old['operators'];k=len(ops)
    # The scene and clutter pool are identical across rungs, before initial labels.
    nclutter=max(int(np.ceil(.075*ntrue))+2,int(gen.poisson(gen.uniform(.25,.55)*50*k)))
    for _ in range(nclutter):
        v=int(gen.integers(k));tick=int(gen.choice(old['clocks'][v]));j=ops[v];near=gen.random()<.5
        origin=-1
        if near and n:
            origin=int(gen.integers(n));z=float(j@truth[tick,origin,:4])+gen.normal(0,GLINT_SIGMA)
        elif near:
            variance=j@marginal_covariance(MOTION,float(GRID[tick]))[:4,:4]@j+GLINT_SIGMA**2
            z=gen.normal(0,np.sqrt(variance))
        else:z=gen.normal()
        events.append((Report(GRID[tick],np.array([z]),j[None]),-1,v,'near' if near else 'broad',origin))
    stream(seed,32).shuffle(events)
    reports=[e[0] for e in events];source=np.array([e[1] for e in events]);views=np.array([e[2] for e in events])
    kind=np.array([e[3] for e in events]);origin=np.array([e[4] for e in events])
    labels=np.full(len(reports),NULL,dtype=int)
    for car,name in enumerate(names):labels[source==car]=name
    h=labels.copy();rng=stream(seed,33)
    budget=round(fraction*ntrue);available=['wrong','omit','plant'] if n>=2 else ['omit','plant']
    schedule=np.resize(rng.permutation(available),budget);rng.shuffle(schedule)
    pools=[rng.permutation(np.flatnonzero(source==c)).tolist() for c in range(n)]
    false_pool=rng.permutation(np.flatnonzero(source<0)).tolist()
    changes=[]
    for what in schedule:
        if what=='plant':
            i=false_pool.pop();car=int(rng.integers(n));h[i]=names[car]
        else:
            # Draw the source car independently; events of either type share a
            # without-replacement pool to ensure every change is counted once.
            c=int(rng.choice([v for v,p in enumerate(pools) if p]));i=pools[c].pop()
            car=int(rng.choice([v for v in range(n) if v!=c])) if what=='wrong' else -1
            h[i]=names[car] if car>=0 else NULL
        changes.append(dict(index=int(i),kind=str(what),true_car=int(source[i]),destination_car=car,
                            label_before=int(labels[i]),label_after=int(h[i]),clutter_kind=str(kind[i]),echo_origin=int(origin[i])))
    info=dict(old,view=views,master_indices=np.arange(len(h)),changes=changes,clutter_kind=kind,
              corruption=fraction,measurement_sd=measurement_sd,clutter_shift=clutter_shift(reports))
    return reports,pack(reports),torch.from_numpy(h),torch.from_numpy(labels),source,truth,[np.full(1,measurement_sd) for _ in h],info
