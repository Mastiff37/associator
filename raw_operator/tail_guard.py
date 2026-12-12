"""Prospective development diagnostics for position and identity tails on all ready points."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_lane_kalman import filter_partition
from plot_stage10 import load
from stage10 import attribution, evaluate, qualified, stage_case
from unknown_iterate import variable_scene

DIAG = 10000000
DEV = 11000000
LIMIT = .36


@torch.inference_mode()
def audit(model, start, count, visual=False, *, seeds=None):
    rows = {n:dict(scenes=0, ready=0, real=0, oracle_ready=0, severe=0, severe_scenes=0,
                   identity_severe=0, correct_id_severe=0, oracle_severe=0,
                   mixed=0, clutter=0, square_error=0., worst=0.) for n in range(4)}
    events = []
    examples = {}
    for seed in (range(start, start+count) if seeds is None else seeds):
        n = seed%4
        b, raw, h, y = stage_case(seed, wrong_tracks=True)
        logits = model(raw,h)[0]
        p = logits.argmax(1)
        p = p.masked_fill(p == logits.size(1)-1, -1).numpy()
        y = y.numpy()
        row = rows[n]
        row['scenes'] += 1
        row['clutter'] += int(((p>=0)&(y==12)).sum())
        if not n:
            continue
        _, physical, truth = variable_scene(seed,n)
        t = np.array([r.time for r in b])
        paths = truth(t)
        xy = paths[np.arange(len(b)),physical.clip(0)]
        matched,_,_ = attribution(p,y,12,pred_clutter=-1)
        pos,ready,_ = filter_partition(b,p)
        oracle,oracle_ready,_ = filter_partition(b,np.where(y==12,-1,y))
        ready &= physical>=0
        oracle_ready &= physical>=0
        error = np.linalg.norm(pos-xy,axis=1)
        severe = ready & (error>LIMIT)
        mixed = (p>=0)&(y!=12)&(matched!=y)
        row['real'] += int((y!=12).sum())
        row['ready'] += int(ready.sum())
        row['oracle_ready'] += int(oracle_ready.sum())
        row['mixed'] += int(mixed.sum())
        row['severe'] += int(severe.sum())
        row['severe_scenes'] += int(severe.any())
        row['identity_severe'] += int((severe&mixed).sum())
        row['correct_id_severe'] += int((severe&~mixed).sum())
        row['oracle_severe'] += int((oracle_ready&(np.linalg.norm(oracle-xy,axis=1)>LIMIT)).sum())
        row['square_error'] += float((error[ready]**2).sum())
        old_worst = row['worst']
        row['worst'] = max(old_worst,float(error[ready].max(initial=0.)))
        for i in np.flatnonzero(severe):
            idx = np.where(y==matched[i])[0]
            target = int(physical[idx[0]]) if len(idx) else -1
            # This simulator's lane measurements observe position only.
            # Compute true noiseless measurement separation for diagnosis only.
            sep = float(np.linalg.norm(b[i].J[:,:2]@(xy[i]-paths[i,target]))/.004) if target>=0 else None
            events.append(dict(seed=seed,index=int(i),time=float(t[i]),error=float(error[i]),mixed=bool(mixed[i]),
                  start='unassigned' if h[i]==12 else 'wrong' if h[i]!=y[i] else 'correct',
                  separation_sigma=sep, actual_vehicle=int(physical[i]),assigned_vehicle=target))
        if visual and (seed in (start+1,start+2,start+3) or (n==3 and row['worst']>old_worst)):
            key = 'fixed_'+str(n) if seed in (start+1,start+2,start+3) else 'worst'
            value = (seed,t,physical,p,xy,pos,ready,truth(np.linspace(0,50,150)))
            examples[key] = value
            if n==3 and row['worst']>old_worst: examples['worst']=value
    for n,row in rows.items():
        row['rms']=(row.pop('square_error')/max(row['ready'],1))**.5
        row['passed']=not n or (row['severe']<=.001*row['ready'] and row['severe_scenes']<=.05*row['scenes'])
    return dict(start=start, count=count,rows=rows,events=events,tail_pass=all(r['passed'] for r in rows.values())),examples


def plot(examples, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys=('fixed_1','fixed_2','fixed_3','worst')
    fig,axes=plt.subplots(4,2,figsize=(9,11),layout='constrained')
    for axesrow,key in zip(axes,keys):
        seed,t,physical,p,xy,pos,ready,paths=examples[key]
        a,b=axesrow
        for j in range(paths.shape[1]):
            color=plt.get_cmap('tab10')(j)
            a.plot(*paths[:,j].T,'--',color=color,alpha=.5)
            ix=ready & (physical==j)
            b.scatter(t[ix],np.linalg.norm(pos[ix]-xy[ix],axis=1),s=6,c=[color])
        for lab in np.unique(p[p>=0]):
            members=physical[(p==lab)&(physical>=0)]
            ix=np.flatnonzero((p==lab)&ready);ix=ix[t[ix].argsort()]
            a.plot(*pos[ix].T,'.-',c=plt.get_cmap('tab10')(np.bincount(members).argmax()) if len(members) else '.5',ms=2,lw=.8)
        for i in np.flatnonzero(ready & (np.linalg.norm(pos-xy,axis=1)>LIMIT)):
            a.plot([xy[i,0],pos[i,0]],[xy[i,1],pos[i,1]],':k',lw=.9)
        a.set(aspect='equal',title=f'{"Largest three-car error" if key=="worst" else "Fixed example"} · {seed}')
        b.axhline(LIMIT,c='.4',ls=':',lw=1);b.set(ylabel='Position error',xlabel='Time (s)')
    fig.suptitle('Generative Kalman paths and all filter-ready real reports')
    fig.savefig(out,dpi=135);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();torch.set_num_threads(1)
    m,meta=load(args.checkpoint)
    result,examples=audit(m,DIAG,512,True)
    result['mixed_and_clean']=evaluate(m,start=DIAG,count=512,wrong_tracks=True)
    result['erased_and_clean']=evaluate(m,start=DIAG,count=512)
    result['standard_pass']=qualified(result['mixed_and_clean']) and qualified(result['erased_and_clean'])
    result['checkpoint']=str(args.checkpoint)
    args.output.write_text(json.dumps(result,indent=2));plot(examples,args.output.with_suffix('.png'))
    print(result['standard_pass'],result['tail_pass'],result['rows'])
