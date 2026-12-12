"""Supplemental downstream filter for the deterministic stage10 lane generator.

The latent coefficients are static (Q=0), and R=.004**2 per measured row.
The common prior uses the generator's second moments, averaged over vehicles
in balanced 0/1/2/3-car scenes. It never receives a realized lane or state.
The established stage10 KF and all qualification thresholds are untouched.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from batch_trajectory import DEV, PRESENCE_DEV, FINAL
from plot_stage10 import load
from slot_bridge import rollout
from stage10 import stage_case
from unknown_iterate import variable_scene


def uniform_second(lo, hi):
    return (lo*lo + lo*hi + hi*hi)/3


def coefficient_prior():
    cos_mean = np.sinc(.6/np.pi)
    cos_sq = .5*(1 + np.sinc(1.2/np.pi))
    sin_sq = 1 - cos_sq
    long_var = .027**2/2
    side_var = uniform_second(-.072, .072)/2
    c = np.diag([.45**2/3 + (5/12)*uniform_second(.72, 1.13)/2,
                 uniform_second(.007, .018)/2, long_var*cos_sq, long_var*sin_sq,
                 side_var*cos_sq, side_var*sin_sq])
    c[1,2] = c[2,1] = (.007+.018)/2*.027*cos_mean/2
    return np.kron(c, np.eye(2))


def operator(t):
    u = t-25
    a, b = .1*u, .08*u
    pos = np.array([1, u, np.sin(a), np.cos(a), np.sin(b), np.cos(b)])
    vel = np.array([0, 1, .1*np.cos(a), -.1*np.sin(a), .08*np.cos(b), -.08*np.sin(b)])
    return np.kron(np.stack((pos, vel)), np.eye(2))


def filter_partition(reports, labels):
    order = np.argsort([r.time for r in reports], kind='stable')
    estimates = np.full((len(reports),2), np.nan)
    ready = np.zeros(len(reports), dtype=bool)
    innovation = np.full(len(reports), np.nan)
    state = {}
    for i in order:
        lab = labels[i]
        if lab < 0:
            continue
        if lab not in state:
            state[lab] = (np.zeros(12), coefficient_prior(), 0)
        x, p, n = state[lab]
        r = reports[i]
        basis = operator(r.time)
        h = r.J @ basis
        hp = h @ p
        noise = np.eye(len(r.z))*.004**2
        s = hp @ h.T + noise
        delta = r.z - h @ x
        innovation[i] = delta @ np.linalg.solve(s, delta)/len(delta)
        gain = np.linalg.solve(s, hp).T
        x = x + gain @ delta
        a = np.eye(len(x))-gain @ h
        p = a @ p @ a.T + gain @ noise @ gain.T
        state[lab] = (x, p, n+1)
        estimates[i] = basis[:2] @ x
        ready[i] = n >= 3 and np.trace(basis[:2] @ p @ basis[:2].T) < .01
    return estimates, ready, innovation


@torch.inference_mode()
def audit(paths, start=DEV):
    models = {name:load(path)[0] for name,path in paths.items()}
    metrics = defaultdict(lambda: defaultdict(list))
    cases = {}
    for seed in range(start+1, start+96):
        count = seed%4
        if not count:
            continue
        b, raw, prev, y = stage_case(seed, wrong_tracks=True)
        _, physical, truth = variable_scene(seed, count)
        times = np.array([r.time for r in b])
        xy = truth(times)[np.arange(len(b)), physical.clip(0)]
        parts = {'oracle':y.masked_fill(y==12, -1), 'input':prev.masked_fill(prev==12, -1)}
        for name, m in models.items():
            if hasattr(m, 'predict_partition'):
                parts[name] = m.predict_partition(raw, prev)
            else:
                _, labels = rollout(m,b,raw,prev,passes=1)
                parts[name] = labels.masked_fill(labels==12,-1)
        filtered = {name:filter_partition(b, labels.numpy()) for name, labels in parts.items()}
        common = np.logical_and.reduce([v[1] for v in filtered.values()]) & (physical>=0)
        per_case = {}
        for name, (pos, ready, nis) in filtered.items():
            own = ready & (physical>=0)
            d = np.linalg.norm(pos[common] - xy[common], axis=1)
            row = metrics[str(count)][name]
            own_error = np.linalg.norm(pos[own]-xy[own],axis=1)
            row.append((int(own.sum()), d, nis[own], own_error))
            per_case[name] = dict(ready_real=int(own.sum()), common=len(d),
                                  max_all_ready=float(own_error.max()) if len(own_error) else None,
                                  max_common=float(d.max()) if len(d) else None)
        cases[seed] = per_case
    result = {}
    for count, methods in metrics.items():
        result[count] = {}
        for name, rows in methods.items():
            e = np.concatenate([r[1] for r in rows])
            nis = np.concatenate([r[2] for r in rows])
            all_ready = np.concatenate([r[3] for r in rows])
            result[count][name] = dict(all_ready_rms=float(np.sqrt(np.mean(all_ready**2))),
                all_ready_p95=float(np.quantile(all_ready,.95)), all_ready_max=float(all_ready.max()),
                ready_real=sum(r[0] for r in rows), common_points=len(e),
                rms=float(np.sqrt(np.mean(e**2))), p95=float(np.quantile(e,.95)),
                max=float(e.max()), mean_nis_ready=float(nis.mean()))
    return dict(development_start=start, Q=0, R=.004**2,
                checkpoints={k:str(p) for k,p in paths.items()}, metrics=result,cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--start', type=int, choices=(DEV, PRESENCE_DEV), default=DEV)
    parser.add_argument('--independent-report', type=Path, help='Official result already generated from this checkpoint')
    args = parser.parse_args()
    if args.independent_report:
        if len(args.checkpoints) != 1:
            parser.error('Independent audit takes only the qualifying arm')
        path = args.checkpoints[0]
        meta = torch.load(path, weights_only=True)
        official = json.loads(args.independent_report.read_text())
        if not (meta['phase']=='validation_gate' and official['step']==meta['step']
                and args.independent_report.parent.resolve()==path.parent.resolve()
                and official['seed_start']==FINAL[meta['variant']]):
            parser.error('Independent suite is locked')
        args.start = official['seed_start']
    torch.set_num_threads(1)
    result = audit({p.parent.name:p for p in args.checkpoints}, args.start)
    if len(args.checkpoints)==1:
        name = args.checkpoints[0].parent.name
        worst = max((row[name]['max_common'],int(seed)) for seed,row in result['cases'].items()
                    if int(seed)%4==3 and row[name]['max_common'] is not None)
        result['worst_three_car_shared_point'] = dict(seed=worst[1], error=worst[0])
        all_ready = max((row[name]['max_all_ready'],int(seed)) for seed,row in result['cases'].items()
                        if int(seed)%4==3 and row[name]['max_all_ready'] is not None)
        result['worst_three_car_all_ready'] = dict(seed=all_ready[1], error=all_ready[0])
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result['metrics']['3'], indent=2))
