"""Replay the largest equal-span RMS change from removing retained planted returns."""
import argparse,json
from pathlib import Path
import torch
from audit_scored_iteration import model_from
from scored_iteration import roll
from threeway_scene import scene
from train_directional import PARENT
from tracklet_rms import oracle_paths,evaluate_paths
from sensor_audit import save


@torch.inference_mode()
def diagnose(initial,ck,out):
    torch.set_num_threads(1);choices=[]
    for f in initial.glob('scene_*.json'):
        row=json.loads(f.read_text())
        for t in row['frozen'][-1]['paths']['tracklets']:
            for u in row['frozen_without_plants']['paths']['tracklets']:
                if all(t[k]==u[k] for k in ('group','majority','start','end')) and 'identity_rms' in t and 'identity_rms' in u:
                    choices.append((t['identity_rms']-u['identity_rms'],row['seed'],t['majority'],t,u))
    _,seed,car,old,scrub=max(choices,key=lambda v:v[0])
    d=scene(seed,.10);oracle=oracle_paths(d);receipt=dict(seed=seed,car=car,frozen=old,frozen_minus_plants=scrub)
    for name,path in [('frozen',PARENT),('learned10',ck)]:
        m,_=model_from(path);parts=roll(m,d,2)[0]
        tracks=evaluate_paths(d,parts[-1],oracle)['tracklets']
        receipt[name+'_car']=[t for t in tracks if t['majority']==car]
        plant=[v['index'] for v in d[-1]['changes'] if v['kind']=='plant']
        receipt[name+'_retained']=sum(int(parts[-1][i]>=0) for i in plant)
    save(out,receipt)
    print(seed,car,old['identity_rms'],scrub['identity_rms'],receipt['learned10_car'][0].get('identity_rms'),old['identity_oracle_rms'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('initial','ck','out'):p.add_argument(name,type=Path)
    a=p.parse_args();diagnose(a.initial,a.ck,a.out)


@torch.inference_mode()
def endpoint_example(out,checkpoint):
    """Inspect the strongest sustained excess if the held-out endpoint has a flag."""
    from audit_rts import grid_states
    from maneuver import GRID,MOTION
    import numpy as np
    candidates=[]
    root=json.loads((out/'protocol.json').read_text())
    for path in out.glob('scene_*.json'):
        row=json.loads(path.read_text());end=row['trained'][-1]
        for tr in end['paths']['tracklets']:
            if tr.get('majority') in end['broken'] and 'identity_window' in tr:
                candidates.append((tr['identity_window'],row['seed'],tr))
    if not candidates:return None
    _,seed,tr=max(candidates,key=lambda v:v[0]);car=tr['majority'];g=tr['group'];when=tr['identity_time']
    d=scene(seed,root['fraction']);b,_,_,_,src,truth,noise,info=d
    m,_=model_from(checkpoint);p=roll(m,d,2)[0][-1]
    planted=np.array([e['index'] for e in info['changes'] if e['kind']=='plant'],int)
    scrub=p.copy();scrub[planted]=-1
    keep=p.copy();keep[(p==g)&(src!=car)]=-1
    vals={}
    no_foreign=p.copy();no_foreign[(p==g)&(src>=0)&(src!=car)]=-1
    no_false=p.copy();no_false[(p==g)&(src<0)]=-1
    for name,part,group in [('endpoint',p,g),('without_plants',scrub,g),('without_wrong_cars',no_foreign,g),('without_any_clutter',no_false,g),('only_own_true_reports',keep,g),('correct',src,car)]:
        estimates=grid_states(b,noise,part,GRID,MOTION)
        if group not in estimates:continue
        sm=estimates[group][1];ok=(abs(GRID-when)<=.5)&np.isfinite(sm).all(1)
        vals[name]=dict(epochs=int(ok.sum()),mean_error=float(np.linalg.norm(sm[ok]-truth[ok,car,:2],axis=1).mean()) if ok.any() else None)
    result=dict(seed=seed,car=car,time=when,same_window=vals,wrong_car_reports=int(((p==g)&(src>=0)&(src!=car)).sum()),clutter_in_group=int(((p==g)&(src<0)).sum()),planted_in_group=int((p[planted]==g).sum()))
    save(out/'endpoint_diagnosis.json',result)
    return result
