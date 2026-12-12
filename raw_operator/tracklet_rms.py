"""Score a whole uninterrupted RTS tracklet against one truth on a common grid."""
import numpy as np
from audit_rts import grid_states
from maneuver import GRID,MOTION


def oracle_paths(data):
    b,_,_,_,src,_,noise,_=data
    return grid_states(b,noise,src,GRID,MOTION)


def evaluate_paths(data,p,oracle):
    b,_,_,_,src,states,noise,_=data
    n=states.shape[1];t=np.array([v.time for v in b])
    tracks=grid_states(b,noise,p,GRID,MOTION)
    covered=np.zeros((n,len(GRID)),bool)
    truth_support=np.stack([np.isfinite(oracle[c][1][:,0]) for c in range(n)]) if n else covered.copy()
    rows=[]
    for label,(_,smooth) in tracks.items():
        epochs=np.flatnonzero(np.isfinite(smooth[:,0]))
        for ix in np.split(epochs,np.flatnonzero(np.diff(epochs)>1)+1):
            if not len(ix):continue
            reports=(p==label)&(t>=GRID[ix[0]])&(t<=GRID[ix[-1]])
            counts=np.bincount(src[reports&(src>=0)],minlength=n)
            row=dict(group=int(label),start=float(GRID[ix[0]]),end=float(GRID[ix[-1]]),
                     real=int(counts.sum()),clutter=int((reports&(src<0)).sum()),members=int(reports.sum()),
                     majority=int(counts.argmax()) if counts.sum() else -1,
                     majority_count=int(counts.max(initial=0)))
            if n:
                # Match by geometry once for the entire tracklet, then restrict
                # BOTH estimates to the oracle-supported epochs of that one car.
                sq=np.square(smooth[ix,None]-states[ix,:,:2]).sum(-1)
                available=truth_support[:,ix].T
                n_common=available.sum(0)
                mean=np.divide((sq*available).sum(0),n_common,out=np.full(n,np.inf),where=n_common>0)
                car=int(mean.argmin())
                common=ix[truth_support[car,ix]]
                row.update(car=car,common=len(common))
                if len(common):
                    delta=np.linalg.norm(smooth[common]-states[common,car,:2],axis=1)
                    ref=np.linalg.norm(oracle[car][1][common]-states[common,car,:2],axis=1)
                    excess=delta-ref
                    # A full second of excess error identifies a visible departure
                    # for inspection; a single flipped label cannot trigger this.
                    sustained=np.convolve(excess,np.ones(5)/5,'valid') if len(common)>=5 else np.array([])
                    if len(sustained):
                        continuous=common[4:]-common[:-4]==4
                        sustained[~continuous]=-np.inf
                    mid=int(np.argmax(sustained))+2 if np.isfinite(sustained).any() else int(np.argmax(excess))
                    row.update(rms=float(np.sqrt(np.mean(delta**2))),oracle_rms=float(np.sqrt(np.mean(ref**2))),
                               max_error=float(delta.max()),worst_window=float(max(0,sustained.max(initial=0.))),
                               worst_time=float(GRID[common[mid]]))
                    covered[car,common]=True
            majority=row['majority']
            if majority>=0:
                ixm=ix[truth_support[majority,ix]]
                if len(ixm)>=5:
                    actual=states[ixm,majority,:2]
                    d=np.linalg.norm(smooth[ixm]-actual,axis=1)
                    o=np.linalg.norm(oracle[majority][1][ixm]-actual,axis=1)
                    ex=np.convolve(d-o,np.ones(5)/5,'valid')
                    ex[ixm[4:]-ixm[:-4]!=4]=-np.inf
                    if np.isfinite(ex).any():
                        j=int(ex.argmax())
                        row.update(identity_rms=float(np.sqrt(np.mean(d*d))),identity_oracle_rms=float(np.sqrt(np.mean(o*o))),
                                   identity_window=float(ex[j]),identity_time=float(GRID[ixm[j+2]]),
                                   window_oracle_error=float(o[j:j+5].mean()),window_path_error=float(d[j:j+5].mean()))
            rows.append(row)
    best_counts=np.bincount([q['car'] for q in rows if q.get('common',0)],minlength=n)
    return dict(tracklets=rows,count=len(rows),truth_count=n,covered_epochs=int(covered.sum()),
                oracle_epochs=int(truth_support.sum()),covered_cars=int((best_counts>0).sum()),
                fragments=int(np.maximum(best_counts-1,0).sum()),
                missing_cars=int((best_counts==0).sum()),
                member_purity_numerator=sum(q['majority_count'] for q in rows),
                member_purity_denominator=sum(q['members'] for q in rows))
