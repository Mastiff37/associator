"""Replay a diagnosed noise-sensitive drive, keeping reports and R fixed for each membership comparison."""
from pathlib import Path
import json
import numpy as np
import torch
from scored_iteration import roll
from audit_scored_iteration import model_from
from audit_measurement_noise import errors,car_curves
from tracklet_rms import oracle_paths
from threeway_scene import scene
from sensor_audit import save


def forensic_plot(seed):
    d=scene(seed,.15);idx,res=errors(d);info=d[-1];out=[]
    for k in range(len(info['operators'])):
        choose=info['view'][idx]==k;a=res[choose];z=np.array([d[0][i].z.item() for i in idx[choose]])
        out.append(dict(sensor=k+1,true=len(a),sd=float(a.std()),rms=float(np.sqrt(np.mean(a*a))),maximum=float(abs(a).max()),
                        raw_span=float(z.max()-z.min()),first_clock_epochs=(np.asarray(info['clocks'][k][:5])*.25).tolist()))
    return dict(seed=seed,sensors=out)


@torch.inference_mode()
def compare(seed,weights):
    lo,hi=[scene(seed,.15,measurement_sd=sd) for sd in (.004,.006)]
    out={}
    for key,path in weights.items():
        m,_=model_from(path);low=roll(m,lo,2)[0][-1];high=roll(m,hi,2)[0][-1]
        oracle=oracle_paths(hi)
        groups=[car_curves(hi,p) for p in (low,high)]
        details=[]
        for c in range(hi[5].shape[1]):
            if any(c not in g for g in groups):continue
            curves=[oracle[c][1]]+[g[c] for g in groups]
            use=np.isfinite(np.stack(curves)).all((0,2));truth=hi[5][use,c,:2]
            rms=[float(np.sqrt(np.square(a[use]-truth).sum()/use.sum())) for a in curves]
            details.append(dict(car=c,epochs=int(use.sum()),high_correct=rms[0],high_with_low_membership=rms[1],high_with_high_membership=rms[2]))
        out[key]=details
    ops=hi[-1]['operators'];projection=ops[:,:2]
    return dict(seed=seed,sensors=len(ops),position_projection_singular_values=np.linalg.svd(projection,compute_uv=False).tolist(),results=out)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--trained',type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    weights={'frozen':Path(__file__).parent/'threeway15_run/resume.pt'}
    if a.trained:weights['mixed']=a.trained
    save(a.out,dict(original=forensic_plot(987328041328375422107),diagnosed=compare(440310657081741087467,weights),
                      poorly_observed=compare(440310657081740886421,weights)))
