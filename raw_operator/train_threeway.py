"""Learn to reject planted clutter during actual scored two-pass rollouts."""
import fcntl,json,secrets
from pathlib import Path
import numpy as np
import torch
from audit_scored_iteration import model_from
from scored_iteration import ScoredPass,loss,roll
from threeway_scene import scene
from easy_consensus import atomic
from train_directional import PARENT
from sensor_scene import draw
from sensor_audit import save

STEPS=500


def train(out,fraction,limit=None,*,mixed_noise=False):
    cap=240 if mixed_noise else STEPS
    if limit not in (None,cap):raise ValueError(f'This three-way run has {cap} steps')
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=out/'protocol.json'
        if not protocol.exists():save(protocol,dict(root=secrets.randbits(30),fraction=fraction,mixed_noise=mixed_noise))
        spec=json.loads(protocol.read_text());assert spec['fraction']==fraction and spec.get('mixed_noise',False)==mixed_noise
        path=out/'resume.pt'
        parent=PARENT if fraction==.10 else Path(__file__).parent/'threeway10_run/resume.pt'
        if mixed_noise:parent=Path(__file__).parent/'threeway15_run/resume.pt'
        _,base=model_from(parent)
        c=torch.load(path,weights_only=True) if path.exists() else None
        if c and (c['root']!=spec['root'] or c['fraction']!=fraction):raise ValueError('Unmatched checkpoint')
        if c and c['phase']=='complete':print('complete',c['step']);return
        torch.manual_seed(spec['root']);m=ScoredPass(contrast=True,recurrent=True,report_presence=True)
        m.load_state_dict(base['model'],strict=fraction!=.10)
        opt=torch.optim.AdamW([dict(params=m.presence_head.parameters(),lr=.00030 if mixed_noise else .002 if fraction==.10 else .00065),
                               dict(params=[p for k,p in m.named_parameters() if not k.startswith('presence_head.')],lr=.000075 if mixed_noise else .00017)])
        start=0
        if c:m.load_state_dict(c['model']);opt.load_state_dict(c['opt']);start=c['step']
        rows=[]
        for i in range(start+1,cap+1):
            n=(0,1,2,3,2,3,3,1)[i%8];seed=draw(spec['root'],1,i,4)[n]
            rate=.10 if fraction>.10 and not mixed_noise and (i+i//8)%4==0 else fraction
            sd=.006 if mixed_noise and i%3!=0 else .004
            d=scene(seed,rate,measurement_sd=sd)
            ps,es,z=roll(m,d,2)
            obj=0
            for stage,v in enumerate(z):
                actor=loss(v,d[3],previous=ps[stage],edit_weight=.02)
                # Independently supervise real-vs-false at each stage, including
                # false positives in groups; membership NLL remains set-matched.
                eligible=(d[3]==12)&(torch.from_numpy(ps[stage])>=0)
                if eligible.any():actor=actor-.12*v[eligible,-1].mean()
                obj=obj+actor/2
            opt.zero_grad(set_to_none=True);obj.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
            rows.append(dict(step=i,seed=seed,fraction=rate,measurement_sd=sd,changes=d[-1]['changes'],
                             scores=[e.totals(p) for p,e in zip(ps,es)]))
            if i%(40 if mixed_noise else 50):continue
            save(out/f'steps_{i:04d}.json',rows);rows=[]
            phase='complete' if i==cap else 'rolling'
            atomic(dict(root=spec['root'],fraction=fraction,threeway=True,arm='scored',report_presence=True,
                        contrast=True,recurrent=True,phase=phase,step=i,**({'measurement_sd':.006,'mixed_noise':True} if mixed_noise else {}),model=m.state_dict(),opt=opt.state_dict()),path)
            print(fraction,i,phase,flush=True)
