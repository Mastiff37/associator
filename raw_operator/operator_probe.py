"""Controlled observability probe, not an associator or training prior."""
import numpy as np
from core import Report

def parallel_ambiguity(moving=False,n=20,seed=924):
    """Two civilian tracks whose fixed-J reports are exactly indistinguishable."""
    rng=np.random.default_rng(seed)
    rows=[]
    ids=[]
    for t in np.linspace(0,38,n):
        # Both vehicles share the same longitudinal speed. Their lateral
        # coordinates differ. Sensor rotation is independent of either.
        theta=.018*t if moving else 0.
        c,s=np.cos(theta),np.sin(theta)
        j=np.array([[c,s,0.,0.],[0.,0.,c,s]])
        for k,lat in enumerate((-0.4,0.4)):
            true=np.array([.035*t,lat,.035,0.])
            rows.append(Report(t,j@true,j.copy()));ids.append(k)
    perm=rng.permutation(len(rows))
    return [rows[q] for q in perm],np.array(ids)[perm]
