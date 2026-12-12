"""Matched, checkpointed one-pass training on maneuver scenes and easy replay."""
import fcntl
import json
import time
from pathlib import Path

import numpy as np
import torch

from batch_anchor import model_for
from batch_trajectory import objective
from easy_consensus import atomic
from maneuver import DEV, EASY_DEV, STREAM, GRID, MOTION, scene
from stage10 import evaluate, qualified, stage_case
from tail_guard import audit, LIMIT


def simulation(seed,clean,mixed):
    b,x,h,y,src,states,noise=scene(seed,clean=clean,erased=not mixed)
    ts=np.array([round(r.time/.25) for r in b])
    xy=states[ts,src.clip(0),:2] if seed%4 else np.zeros((len(b),2))
    return b,x,h,y,src,xy,noise,MOTION


def validate(model,hard_base=DEV,easy_base=EASY_DEV,count=96):
    tails={n:dict(scenes=0, points=0, severe=0, scenes_severe=0, wrong_severe=0) for n in range(4)}
    def observe(seed,d,ok,mixed,known,correct):
        r=tails[seed%4];bad=ok&(d>LIMIT)
        r['scenes']+=1;r['points']+=int(ok.sum());r['severe']+=int(bad.sum())
        r['scenes_severe']+=int(bad.any());r['wrong_severe']+=int((bad&mixed).sum())
    hard=evaluate(model,start=hard_base,count=count,wrong_tracks=True,simulation=simulation,observe=observe)
    erased=evaluate(model,start=hard_base,count=count,simulation=simulation)
    easy=evaluate(model,start=easy_base,count=count,wrong_tracks=True)
    replay=evaluate(model,start=easy_base,count=count)
    easy_tail,_=audit(model,easy_base,count)
    passed=all(qualified(v) for v in (hard,erased,easy,replay))
    tail_ok=all(r['severe']<=.001*r['points'] and r['scenes_severe']<=.05*r['scenes'] for r in tails.values())
    return dict(hard=hard,hard_erased=erased,easy=easy,easy_erased=replay,
                tails=tails,easy_tail=easy_tail['rows'],standard_pass=passed,
                hard_tail_pass=tail_ok,easy_tail_pass=easy_tail['tail_pass'],
                passed=passed and tail_ok and easy_tail['tail_pass'])


def train(out,variant):
    torch.set_num_threads(1);torch.manual_seed(51671)
    rival=variant=='maneuver-rival'
    stream=20000000 if rival else STREAM
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        model=model_for(variant)
        opt=torch.optim.AdamW(model.parameters(),lr=.00025)
        ck=out/'resume.pt'
        step=hits=0;active=0.
        if ck.exists():
            c=torch.load(ck,weights_only=True)
            if c['variant']!=variant or c['stream']!=stream:raise ValueError('incompatible resume')
            if c['phase']!='training':return
            model.load_state_dict(c['model']);opt.load_state_dict(c['opt'])
            step,hits,active=c['step'],c['hits'],c['active']
        else:
            c=torch.load(Path(__file__).parent/'batch_candidate_presence_run/resume.pt',weights_only=True)
            assert c['step']==5200 and c['phase']=='validation_gate'
            if rival:
                ancestor=torch.load(Path(__file__).parent/'maneuver_derivative_run/resume.pt',weights_only=True)
                if ancestor['phase']!='screen_cap' or ancestor['step']!=4000:
                    raise ValueError('Requires the terminal maneuver checkpoint')
                model.easy.load_state_dict(c['model'])
                model.moving.load_state_dict(ancestor['model']);model.omitted.load_state_dict(ancestor['model'])
            else:
                warm={k:v for k,v in c['model'].items() if k in model.state_dict()}
                model.load_state_dict(warm,strict=(variant=='maneuver-control'))
                if variant=='maneuver-derivative':
                    with torch.no_grad():
                        model.curve.weight.zero_();model.curve.bias.zero_()
                        model.log_ridge.copy_(torch.tensor([.002,.02,.1,.3,1.,2.,.1,.3,1.,2.]).log().repeat_interleave(2))
        tick=time.monotonic()
        while step<4000:
            step+=1;seed=stream+step
            rng=np.random.default_rng(seed+374195)
            hard=rng.random()<.72;mode=rng.random();clean=mode<.12;erased=.12<=mode<.27
            if hard: _,raw,h,y,*_=scene(seed,clean=clean,erased=erased)
            else: _,raw,h,y=stage_case(seed,clean=clean,wrong_tracks=not erased)
            model.train();outp=model(raw,h);loss=objective(outp,y,wrong_identity_cost=.5 if rival else 0.)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            if step%400:continue
            model.eval();val=validate(model);hits=hits+1 if val['passed'] else 0
            phase='validation_gate' if step>=2000 and hits>=3 else 'screen_cap' if step==4000 else 'training'
            elapsed=active+time.monotonic()-tick
            state=dict(batch_anchor=True,variant=variant,stream=stream,stage=10,wrong_tracks=True,step=step,
                       active=elapsed,hits=hits,phase=phase,model=model.state_dict(),opt=opt.state_dict())
            atomic(state,ck)
            with (out/'checks.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,phase=phase,hits=hits,**val))+'\n')
            print(variant,step,phase,hits,flush=True)
            if phase!='training':return
