"""On-demand paired diagnostics of per-source sampling and whole-batch memberships."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import secrets
import numpy as np
import torch

from audit_maneuver import angles
from audit_rate import counts, native, raw_rts_plot
from kalman import apply
from maneuver import MOTION
from plot_stage10 import load
from sensor_scene import SPAN, capture, draw
from stage10 import attribution

HERE = Path(__file__).resolve().parent
PARENT = HERE/'maneuver_rival_run/resume.pt'


def rates(data):
    b, _, _, _, src, states, _, info = data
    exposure = info['active']
    k, n = exposure.shape
    v = info['view']
    detected = np.array([[( (v==i) & (src==j)).sum() for j in range(n)] for i in range(k)], int)
    totals = Counter(reports=len(b), real=int(detected.sum()), source_car_seconds=k*n*SPAN,
                     car_seconds=n*SPAN, active_seconds=float(exposure.sum()), scenes=1,
                     offered=int(info['offered'].sum()), eligible=int(info['eligible'].sum()))
    return totals, dict(count=detected, wall_hz=detected/SPAN, active_hz=detected/exposure,
                        active_seconds=exposure, target_gaps=info['target_gaps'], source_gaps=info['source_gaps'])


def metrics(data, p, oracle):
    b, _, h, y, src, states, noise, _ = data
    stat = counts(y, p, h, np.ones(len(p), bool))
    stat.update(scenes=1, reports=len(p))
    if not states.shape[1]:
        return stat
    tick = np.array([round(r.time/.25) for r in b])
    truth = states[tick,src.clip(0),:2]
    f, ready, jump, sm = apply(b, noise, p, return_rts=True, motion=MOTION)
    of, oready, ojump, osm = oracle
    ready = ready & (src >= 0)
    both = ready & oready
    err = np.linalg.norm(sm[:,:2]-truth, axis=1)
    oe = np.linalg.norm(osm[:,:2]-truth, axis=1)
    fw = np.linalg.norm(f[:,:2]-truth, axis=1)
    ow = np.linalg.norm(of[:,:2]-truth, axis=1)
    wrong = (p>=0)&(src>=0)&(attribution(p,y.numpy(),12,pred_clutter=-1)[0]!=y.numpy())
    severe = ready & (err>.36)
    fsev = ready & (fw>.36)
    stat.update(ready=int(ready.sum()), severe=int(severe.sum()), wrong_severe=int((wrong&severe).sum()),
                severe_scenes=int(severe.any()), forward_severe=int(fsev.sum()), forward_severe_scenes=int(fsev.any()),
                wrong_scenes=int(wrong.any()), oracle_severe=int((oready & (oe>.36)).sum()), oracle_ready=int(oready.sum()),
                common=int(both.sum()), repaired_sse=float(np.square(err[both]).sum()), oracle_sse=float(np.square(oe[both]).sum()),
                forward_oracle_sse=float(np.square(ow[both]).sum()), all_ready_sse=float(np.square(err[ready]).sum()),
                clean_points=int((ready & ~wrong & (fw<.05) & (jump<.05)).sum()),
                oracle_clean=int((oready & (ow<.05) & (ojump<.05)).sum()))
    return stat


@torch.inference_mode()
def evaluate(models, seeds, *, details=True, match_endpoints=True):
    table = defaultdict(lambda: defaultdict(Counter))
    cases = []
    exposure = defaultdict(Counter)
    for seed in seeds:
        lo, hi = capture(seed,match_endpoints=match_endpoints)
        ids = lo[-1]['master_indices']
        row = dict(seed=seed, n=seed%4)
        if match_endpoints:
            if any(not torch.equal(a,b[ids]) for a,b in zip(lo[1],hi[1])) or lo[1][0].max()!=hi[1][0].max():
                raise AssertionError('Paired input values or observed span changed')
        if not torch.equal(hi[2][ids],lo[2]) or not torch.equal(hi[3][ids],lo[3]):
            raise AssertionError('Paired labels changed')
        for label, data in [('sparse',lo), ('rich',hi)]:
            b,x,h,y,src,states,noise,_ = data
            totals, _ = rates(data)
            exposure[label].update(totals)
            oracle = apply(b, noise, np.where(y.numpy()==12,-1,y.numpy()), return_rts=True, motion=MOTION) if seed%4 else None
            shared = np.ones(len(y),bool) if label=='sparse' else np.isin(np.arange(len(y)), ids)
            for name, model in models.items():
                p = model.predict_partition(x,h).numpy()
                m = metrics(data,p,oracle)
                s = counts(y,p,h,shared)
                table[name+'/'+label][str(seed%4)].update(m)
                table[name+'/'+label+'_shared'][str(seed%4)].update(s)
                if details: row[name+'/'+label] = dict(full=m, shared=s)
        cases.append(row)
    return dict(table=table, exposure=exposure, cases=cases, match_endpoints=match_endpoints)


@torch.inference_mode()
def plot(model, root, dest, batch=0):
    for seed in draw(root, 4, batch, 256):
        if seed%4!=3:continue
        configs=[]
        lo, hi=capture(seed)
        state=hi[5]
        if not any(np.any(valid & (abs(a)>=np.pi/4)) for a,valid in (angles(state[:,i,:2]) for i in range(3))):continue
        receipt={}
        for data, label in [(lo,'Sparse'), (hi,'Rich')]:
            p=model.predict_partition(data[1],data[2]).numpy()
            total,mat=rates(data)
            receipt[label]=dict(totals=total,per_source_car=mat,association=counts(data[3],p,data[2],np.ones(len(p),bool)))
            configs.append((data,p,label))
        raw_rts_plot(configs,seed,dest)
        return dict(seed=seed,measured=receipt)
    raise RuntimeError('No qualifying bend in fresh plot draw')


def save(out, obj):
    part=out.with_suffix(out.suffix+'.tmp')
    part.write_text(json.dumps(obj, default=native, indent=2, allow_nan=False))
    part.replace(out)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--candidate',type=Path)
    p.add_argument('--count',type=int,default=64)
    p.add_argument('--phase', choices=('frozen','confirmation'), default='frozen')
    args=p.parse_args()
    root=secrets.randbits(30)
    args.output.mkdir(parents=True,exist_ok=True)
    dest=args.output/f'{args.phase}_{root}.json'
    torch.set_num_threads(1)
    models={'rival':load(PARENT)[0]}
    if args.candidate:models['candidate']=load(args.candidate)[0]
    seeds=draw(root, 0 if args.phase=='frozen' else 3,0,args.count)
    result=evaluate(models,seeds)
    result.update(root=root, phase=args.phase, checkpoint=str(args.candidate or PARENT),
                  plot=plot(list(models.values())[-1],root,dest.with_suffix('.png')))
    save(dest,result)
    print(dest,flush=True)

if __name__=='__main__': main()
