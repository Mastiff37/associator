"""One hard readout, fresh independent observations and no Kalman training target."""
import fcntl
from pathlib import Path
import secrets
import torch
from batch_anchor import model_for
from independent_audit import BASE,run
from sensor_audit import load,save
from sensor_scene import independent_scene,draw
from batch_trajectory import objective
from easy_consensus import atomic


def train(out,limit=None,variant='sensor-peer'):
    cross=variant=='sensor-cross-view'
    cap=1200 if cross else 1600
    if limit not in (None,cap):raise ValueError(f'Registered {cap}-step screen')
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True,parents=True)
    with (out/'run.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=out/'resume.pt'
        state=torch.load(path,weights_only=True) if path.exists() else None
        if state and state['variant']!=variant: raise ValueError('Checkpoint belongs to another variant')
        if state and state['phase']!='training':
            print(state['phase'],state['step']);return
        root=state['stream'] if state else secrets.randbits(30)
        torch.manual_seed(root)
        parent=load(Path(__file__).parent/'sensor_peer_run/resume.pt' if cross else BASE)[0]
        model=model_for(variant)
        model.load_state_dict(parent.state_dict(),strict=False)
        opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=.0018)
        if state:
            model.load_state_dict(state['model']);opt.load_state_dict(state['opt'])
        for step in range(1+(state['step'] if state else 0),cap+1):
            seeds=draw(root,1,step,4)
            seed=seeds[(0,1,2,3,2,3,3,2)[step%8]]
            _,x,h,y,*_=independent_scene(seed)
            model.train()
            output=model(x,h)
            loss=objective(output,y,wrong_identity_cost=.55)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            if step%100:continue
            if step%400==0:
                rows=run({'baseline':parent,'peer':model.eval()},draw(root,2,step,32))
                save(out/f'check_{step}.json',dict(root=root,step=step,cases=rows))
                print(step,[(name,sum(v[name]['stats']['mixed'] for v in rows),sum(v[name]['stats'].get('wrong_severe',0) for v in rows)) for name in ('baseline','peer')],flush=True)
            atomic(dict(step=step,phase='screen_cap' if step==cap else 'training',variant=variant,
                        model=model.state_dict(),opt=opt.state_dict(),stream=root,batch_anchor=True,stage=10,wrong_tracks=True),path)
