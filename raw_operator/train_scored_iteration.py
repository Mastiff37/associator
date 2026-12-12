"""Serial, matched score and no-score arms, with resumable optimizer states."""
import fcntl
from pathlib import Path
import json
import secrets
import torch
from easy_consensus import atomic
from scored_iteration import ScoredPass,scene,roll,loss
from sensor_scene import draw
from sensor_audit import save

WARM=480
CAP=1440


def train(out,limit=None,*,refine=False,recurrent=False):
    cap=480 if recurrent else 800 if refine else CAP
    warm=0 if refine else WARM
    if limit not in (None,cap):raise ValueError(f'Curriculum has {cap} steps per arm')
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=out/'protocol.json'
        if not protocol.exists():save(protocol,dict(root=secrets.randbits(30),warm=warm,cap=cap,refine=refine))
        spec=json.loads(protocol.read_text())
        if spec['cap']!=cap or spec['warm']!=warm:raise ValueError('Different curriculum at this destination')
        root=spec['root']
        for arm in ('scored','control'):
            path=out/(arm+'.pt')
            state=torch.load(path,weights_only=True) if path.exists() else None
            if state and (state['arm']!=arm or state['root']!=root):
                raise ValueError('Resume checkpoint does not match the recorded arm and scene stream')
            if state and state['phase']=='complete':
                print(arm,state['step'],'complete',flush=True);continue
            torch.manual_seed(root)
            model=ScoredPass(contrast=refine,recurrent=recurrent)
            if refine:
                parent=torch.load(out.parent/('scored_contrast_run' if recurrent else 'scored_iteration_run')/(arm+'.pt'),weights_only=True)
                if parent['phase']!='complete':raise ValueError('First curriculum incomplete')
                model.load_state_dict(parent['model'],strict=False)
            opt=torch.optim.AdamW(model.parameters(),lr=.00025 if recurrent else .00035 if refine else .0008)
            start=0
            if state:
                model.load_state_dict(state['model']);opt.load_state_dict(state['opt']);start=state['step']
            pending=[]
            for step in range(start+1,cap+1):
                n=(0,1,2,3,2,3,3,2)[step%8]
                seed=draw(root,1,step,4)[n]
                data=scene(seed)
                depth=1 if step<=warm else 2
                if recurrent and step%4==0:depth=3
                model.train()
                labels,scores,logits=roll(model,data,depth,scored=arm=='scored')
                objective=sum(loss(v,data[3],previous=labels[i],edit_weight=(.015 if recurrent else .12) if refine and i>=1 else 0.) for i,v in enumerate(logits))/depth
                opt.zero_grad(set_to_none=True);objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
                pending.append(dict(step=step,seed=seed,states=[e.totals(p) for p,e in zip(labels,scores)]))
                if step%80:continue
                save(out/f'{arm}_{step:04d}_scores.json',pending);pending=[]
                phase='complete' if step==cap else 'rolling' if step>=warm else 'repair'
                if step%(240 if recurrent else 400 if refine else 480)==0:
                    model.eval()
                    rows=[]
                    with torch.inference_mode():
                        for seed in draw(root,2,step,16):
                            d=scene(seed);ps,es,_=roll(model,d,2,arm=='scored')
                            from audit_rate import counts
                            import numpy as np
                            rows.append(dict(seed=seed,states=[dict(score=e.totals(p),association=counts(d[3],p,d[2],np.ones(len(p),bool))) for p,e in zip(ps,es)]))
                    save(out/f'{arm}_check_{step}.json',rows)
                atomic(dict(step=step,phase=phase,arm=arm,root=root,contrast=refine,recurrent=recurrent,model=model.state_dict(),opt=opt.state_dict()),path)
                if step%240==0:print(arm,step,phase,flush=True)
