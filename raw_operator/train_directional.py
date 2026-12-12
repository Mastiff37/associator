"""Matched two-pass training with and without the independent future-only channel."""
import fcntl
import json
from pathlib import Path
import secrets
import torch
from audit_scored_iteration import model_from
from easy_consensus import atomic
from scored_iteration import ScoredPass, scene, roll, next_memory, loss
from sensor_scene import draw
from sensor_audit import save

HERE=Path(__file__).resolve().parent
PARENT=HERE/'scored_recurrent_run/scored.pt'
STEPS=400


def common_start(parent,data):
    with torch.no_grad():
        p,e,l=roll(parent,data,1)
        return p[1],next_memory(l[0],p[0],e[0])


def totals(partitions,evidence):
    return [dict(forward=e.totals(p),future=e.future.totals(p)) for p,e in zip(partitions,evidence)]


def train(out,limit=None):
    if limit not in (None,STEPS):raise ValueError('Directional screen has 400 matched steps per arm')
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=out/'protocol.json'
        if not protocol.exists():save(protocol,dict(root=secrets.randbits(30),steps=STEPS))
        spec=json.loads(protocol.read_text())
        parent,parent_ck=model_from(PARENT)
        for arm in ('future','forward'):
            path=out/(arm+'.pt')
            c=torch.load(path,weights_only=True) if path.exists() else None
            if c and (c['root']!=spec['root'] or c['use_future']!=(arm=='future')):raise ValueError('Resume mismatch')
            if c and c['phase']=='complete':
                print(arm,c['step'],'complete',flush=True);continue
            torch.manual_seed(spec['root'])
            m=ScoredPass(contrast=True,recurrent=True,directional=True,use_future=arm=='future')
            missing=m.load_state_dict(parent_ck['model'],strict=False)
            assert set(missing.missing_keys)=={'direction.0.weight','direction.0.bias','direction.2.weight','direction.2.bias'}
            assert not missing.unexpected_keys
            opt=torch.optim.AdamW([dict(params=m.direction.parameters(),lr=.002),
                dict(params=[p for name,p in m.named_parameters() if not name.startswith('direction.')],lr=.00010)])
            start=0
            if c:
                m.load_state_dict(c['model']);opt.load_state_dict(c['opt']);start=c['step']
            rows=[]
            for step in range(start+1,STEPS+1):
                n=(0,1,2,3,2,3,3,3)[step%8]
                seed=draw(spec['root'],1,step,4)[n]
                d=scene(seed);p,e,l=roll(m,d,2)
                obj=(loss(l[0],d[3])+loss(l[1],d[3],previous=p[1],edit_weight=.06))/2
                row=dict(step=step,seed=seed,own=totals(p,e))
                if step%4==0:
                    shared,mem=common_start(parent,d)
                    h,s,v=roll(m,d,1,start=shared,memory=mem)
                    obj=(2*obj+loss(v[0],d[3],previous=shared,edit_weight=.06))/3
                    row['common']=totals(h,s)
                opt.zero_grad(set_to_none=True);obj.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
                rows.append(row)
                if step%50:continue
                save(out/f'{arm}_{step:04d}.json',rows);rows=[]
                phase='complete' if step==STEPS else 'rolling'
                atomic(dict(step=step,phase=phase,root=spec['root'],arm='scored',contrast=True,recurrent=True,
                            directional=True,use_future=arm=='future',model=m.state_dict(),opt=opt.state_dict()),path)
                print(arm,step,phase,flush=True)
