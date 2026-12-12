"""Checkpoint a learned competing-identity decision on new sensor draws."""
import fcntl
import json
from pathlib import Path
import secrets
import torch
from batch_anchor import model_for
from batch_trajectory import objective
from easy_consensus import atomic
from maneuver import scene as legacy
from sensor_audit import PARENT, evaluate, save
from sensor_scene import capture, draw, stream
from stage10 import stage_case


def train(out, limit=None):
    cap=960
    if limit not in (None,cap):
        raise ValueError('Use the registered 960-step screen')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ck=out/'resume.pt'
        state=torch.load(ck,weights_only=True) if ck.exists() else None
        if state and state['phase']!='training':
            print('Terminal checkpoint',state['step'],state['phase']);return
        root=state['stream'] if state else secrets.randbits(30)
        torch.manual_seed(root)
        model=model_for('sensor-local')
        parent=model_for('maneuver-rival')
        parent.load_state_dict(torch.load(PARENT,weights_only=True)['model']);parent.eval()
        model.load_state_dict(parent.state_dict(),strict=False)
        model.local.load_state_dict(parent.moving.state_dict(),strict=False)
        with torch.no_grad():
            model.local.curve.weight.zero_();model.local.curve.bias.zero_()
            model.local.log_ridge.fill_(-4.)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.00045)
        if state:
            model.load_state_dict(state['model']);opt.load_state_dict(state['opt'])
        for step in range(1+(state['step'] if state else 0),cap+1):
            seed=draw(root,1,step,4)[step%4]
            rng=stream(seed,90)
            arm=rng.random();mode=rng.random()
            clean=mode<.10;erased=.10<=mode<.22
            if arm<.74:
                data=capture(seed,clean,erased,match_endpoints=False)[int(arm<.56)]
            elif arm<.87:
                data=legacy(seed,clean=clean,erased=erased)
            else:
                data=stage_case(seed,clean=clean,wrong_tracks=not erased)
            _,x,h,y=data[:4]
            model.train()
            loss=objective(model(x,h),y,wrong_identity_cost=1.)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            if step%80:continue
            phase='screen_cap' if step==cap else 'training'
            if step%320==0:
                seeds=draw(root,2,step,32)
                check=evaluate({'rival':parent,'local':model.eval()},seeds,details=False,match_endpoints=False)
                save(out/f'check_{step}.json',dict(step=step,stream=root,**check))
                tab=check['table']
                print(step,[(a,tab[a+'/rich']['3']['mixed'],tab[a+'/rich']['3']['wrong_severe']) for a in ('rival','local')],flush=True)
            atomic(dict(step=step,phase=phase,model=model.state_dict(),opt=opt.state_dict(),variant='sensor-local',
                        stream=root,batch_anchor=True,stage=10,wrong_tracks=True),ck)
