"""Paired whole-scene evaluation under fixed or moving report operators."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from core import RawAssociator
from kalman import apply,reference
from simulator import generate,base

def identity_diagnostics(p,src,y,t,good,usable):
    """Evaluation-only physical-ID impurity and sustained clean-run points."""
    assigned=(p>=0)&(src>=0)
    pairs=np.column_stack((p[assigned],src[assigned]))
    mixed=0
    if len(pairs):
        pair,c=np.unique(pairs,axis=0,return_counts=True)
        # Stable tie convention is by true source index, never input order.
        best={}
        for (pred,origin),n in zip(pair,c):
            if pred not in best or n>best[pred][1]:
                best[pred]=(origin,n)
        mixed=sum(bool(src[i]!=best[p[i]][0]) for i in np.flatnonzero(usable))
    sustained=0
    for label in np.unique(y[y>=0]):
        idx=np.flatnonzero(y==label)
        idx=idx[np.argsort(t[idx],kind='stable')]
        gaps=(p[idx[1:]]!=p[idx[:-1]])|~good[idx[1:]]|~good[idx[:-1]]
        for run in np.split(idx,np.flatnonzero(gaps)+1):
            if len(run)>=5 and good[run[0]] and t[run[-1]]-t[run[0]]>=1.:
                sustained+=len(run)
    return int(mixed),int(sustained)

def span_pair_counts(y,p,t):
    """Correct and possible same-fragment pairs, by the truth time span."""
    counts=np.zeros((4,2),dtype=np.int64)
    for k in np.unique(y[y>=0]):
        at=y==k
        n=at.sum()
        bucket=np.searchsorted([8.,18.,35.],np.ptp(t[at]),side='right')
        pred=p[at&(p>=0)]
        _,pieces=np.unique(pred,return_counts=True)
        counts[bucket,0]+=np.sum(pieces*(pieces-1)//2)
        counts[bucket,1]+=n*(n-1)//2
    return counts.tolist()

def evaluate(weights,dest,count,first,n_sizes,modes,candidate_offset=None,gap_stretch=1.):
    models={}
    for w in weights:
        # Same pre-existing calibration for all continuations; not retuned.
        models[w.stem]=RawAssociator(w,clutter_offset=(-.75 if w==weights[0] or candidate_offset is None else candidate_offset))
    baseline=next(iter(models))
    rows=[]
    for moving in modes:
        for n in n_sizes:
            for family in ('road','map_free'):
                for i in range(count):
                    seed=first+i+(100 if n==10000 else 0)
                    b,y,src,truth,noise=generate(seed,n,motion=family,heterogeneous=i%3==2,
                                                 structured=i%3!=0,moving=moving,gap_stretch=gap_stretch)
                    ref=reference(b,src,truth)
                    t=np.array([r.time for r in b])
                    predictions={name:model(b) for name,model in models.items()}
                    predictions['oracle']=y
                    kf={n:apply(b,noise,p) for n,p in predictions.items()}
                    real=src>=0
                    control=kf[baseline]
                    oracle=kf['oracle']
                    result={}
                    for name,p in predictions.items():
                        x,ready,jump=kf[name]
                        usable=ready&real
                        common=usable&control[1]&oracle[1]
                        count_vec=base.counts(y,p)
                        pair=np.column_stack((y[(p>=0)&real],p[(p>=0)&real]))
                        match,frequency=np.unique(pair,axis=0,return_counts=True)
                        stable=match[frequency>=5]
                        n_frag=np.unique(stable[:,0],return_counts=True)[1]
                        n_merge=np.unique(stable[:,1],return_counts=True)[1]
                        z_error=lambda s,mask:float(((s[mask,:2]-ref[mask])**2).sum())
                        err2=((x[:,:2]-ref)**2).sum(1)
                        clean=[int((usable&(err2<d*d)).sum()) for d in (.03,.06,.10)]
                        good=usable&(err2<.06**2)&(jump<=.06)
                        stable_clean=int(good.sum())
                        mixed,clean_run=identity_diagnostics(p,src,y,t,good,usable)
                        result[name]=dict(counts=count_vec.tolist(),coverage=int(usable.sum()),truth=int(real.sum()),
                                          shared=int(common.sum()),shared_sq=z_error(x,common),
                                          control_shared_sq=z_error(control[0],common),oracle_shared_sq=z_error(oracle[0],common),
                                          j=int((usable&(jump>.06)).sum()),clean=clean,stable_clean=stable_clean,vehicle_impure=mixed,clean_run=clean_run,span_pairs=span_pair_counts(y,p,t),usable_clutter=int((ready&~real).sum()),
                                          fragment_excess=int((n_frag-1).sum()),merge_excess=int((n_merge-1).sum()))
                    rows.append(dict(moving=moving,n=n,family=family,seed=seed,gap_stretch=gap_stretch,metrics=result))
                    dest.write_text(json.dumps(rows,indent=2)+'\n')
                    print(moving,n,family,seed,{a:(round(v['coverage']/v['truth'],3),
                         round((v['shared_sq']/max(1,v['shared']))**.5,3)) for a,v in result.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('weights',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--count',type=int,default=4)
    p.add_argument('--first',type=int,default=406000)
    p.add_argument('--n',type=int,nargs='+',default=[1000,10000])
    p.add_argument('--mode',choices=['both','fixed','moving'],default='both')
    p.add_argument('--candidate-offset',type=float);p.add_argument('--gap-stretch',type=float,default=1.)
    a=p.parse_args();torch.set_num_threads(3)
    evaluate(a.weights,a.out,a.count,a.first,a.n,{'both':[False,True],'fixed':[False],'moving':[True]}[a.mode],a.candidate_offset,a.gap_stretch)
