"""Small development-only Q/R matched measurement-prediction reference.

Uses a Gaussian conditional, never an associator or training input. All
reports are scalar projections; the state, report labels, and true motion are
used only to construct paired synthetic cases and evaluate the predictions.
"""
import json
from argparse import ArgumentParser
from collections import defaultdict

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from matched_motion import Motion

START = 572400
R = .004**2
BOUND = 1.75


def covariance(t, motion, multiplier):
    """Blocks Cov(x_t, x_s) under the specified stochastic motion."""
    eye = np.eye(6)
    p = motion.prior()
    blocks = np.zeros((len(t), len(t), 6, 6))
    transitions = []
    for i, dt in enumerate(np.diff(np.r_[0., t])):
        f, q = motion.transition(dt)
        p = f @ p @ f.T + multiplier*q
        transitions.append((f, q))
        blocks[i, i] = p
        if i:
            blocks[i, :i] = f @ blocks[i-1, :i]
            blocks[:i, i] = np.swapaxes(blocks[i, :i], -1, -2)
    return blocks, transitions


def scene(seed, motion):
    rng = np.random.default_rng(seed)
    n = 3
    t, y = [], []
    for car in range(n):
        stamp = np.cumsum(rng.exponential(1.3, 120))
        stamp = stamp[stamp < 50]
        t.extend(stamp)
        y.extend([car]*len(stamp))
    n_clutter = int(rng.integers(4, 13))
    t.extend(rng.uniform(0, 50, n_clutter))
    y.extend([n]*n_clutter)
    order = np.argsort(t)
    t, y = np.array(t)[order], np.array(y)[order]
    num = rng.integers(3, 6)
    angles = rng.uniform(0, np.pi) + np.arange(num)*np.pi/num + rng.uniform(-.18, .18, num)
    axes = np.c_[np.cos(angles), np.sin(angles), np.zeros((num, 4))]
    j = axes[rng.integers(num, size=len(t))]
    blocks, exact_steps = covariance(t, motion, 1.)
    x = rng.multivariate_normal(np.zeros(6), motion.prior(), size=n)
    states = []
    for f, q in exact_steps:
        x = x@f.T + rng.multivariate_normal(np.zeros(6), q, size=n)
        states.append(x.copy())
    states = np.stack(states)
    z = rng.uniform(-BOUND, BOUND, len(t))
    ids = np.flatnonzero(y<n)
    z[ids] = np.einsum('ij,ij->i', j[ids], states[ids,y[ids]]) + rng.normal(0, R**.5, len(ids))
    h = y.copy()
    selected = rng.choice(ids, round(.1*len(ids)), replace=False)
    wrong = selected[:len(selected)//2]
    h[wrong] = (y[wrong]+rng.integers(1,n,len(wrong)))%n
    h[selected[len(wrong):]] = n
    sep = min(np.linalg.norm(states[:,k,:2]-states[:,m,:2],axis=1).min()
              for k in range(n) for m in range(k))
    return t,j,z,y,h,states,sep,blocks


def predict(t, z, cov, members, direction):
    """One joint Gaussian prediction per query, no self or tied-time evidence."""
    n = 3
    out = np.full((len(z), n), np.nan)
    for k in range(n):
        idx = np.flatnonzero(members == k)
        for i in range(len(z)):
            direction_ok = t[idx]<t[i] if direction == 'past' else t[idx]>t[i] if direction == 'future' else t[idx]!=t[i]
            s = idx[direction_ok]
            var = cov[i,i]
            mean = 0.
            if s.size:
                factor = cho_factor(cov[np.ix_(s,s)], lower=True, check_finite=False)
                rhs = np.column_stack((z[s], cov[s,i]))
                solution = cho_solve(factor, rhs, check_finite=False)
                mean = cov[i,s] @ solution[:,0]
                var -= cov[i,s] @ solution[:,1]
            assert var >= R - 1e-10, var
            out[i,k] = -.5*(np.log(2*np.pi*var) + (z[i]-mean)**2/var)
    return out


def audit(count):
    motion = Motion()
    metrics = defaultdict(lambda: defaultdict(float))
    separation = []
    for seed in range(START, START + count):
        t,j,z,y,h,states,sep,blocks = scene(seed,motion)
        separation.append(float(sep))
        real = y<3
        wrong = real & (h<3) & (h!=y)
        clean_ids = np.flatnonzero(real)
        cases = ('all','separated') if sep>=.20 else ('all',)
        for mult in (0.1, 1., 10.):
            c = blocks if mult==1 else covariance(t,motion,mult)[0]
            cov = np.einsum('id,ijde,je->ij',j,c,j) + R*np.eye(len(t))
            for name, members in (('clean',y),('mixed',h)):
                for direction in ('past','future','both'):
                    logp = predict(t,z,cov,members,direction)
                    for tag in cases:
                        row=metrics[f'{tag}_{mult}_{name}_{direction}']
                        row['scenes']+=1
                        row['wrong']+=int(wrong.sum())
                        row['right_track_max_on_wrong']+=int((logp[wrong].argmax(1)==y[wrong]).sum())
                        row['real']+=len(clean_ids)
                        row['true_logp_sum']+=float(logp[clean_ids,y[real]].sum())
                        row['clutter']+=int((~real).sum())
                        row['clutter_track_above_actual_clutter_density']+=int((logp[~real].max(1)>-np.log(2*BOUND)).sum())
    return dict(start=START, count=count, separation=separation, metrics=metrics)


if __name__ == '__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--count', type=int, default=32)
    p.add_argument('--out')
    a=p.parse_args()
    result = audit(a.count)
    if a.out:
        with open(a.out,'w') as f: json.dump(result,f,indent=2)
    for key,row in result['metrics'].items():
        if 'separated' in key:
            print(key, f"right={row['right_track_max_on_wrong']:.0f}/{row['wrong']:.0f}",
                  f"clutter={row['clutter_track_above_actual_clutter_density']:.0f}/{row['clutter']:.0f}",
                  f"mean_true_logp={row['true_logp_sum']/row['real']:.3f}")
