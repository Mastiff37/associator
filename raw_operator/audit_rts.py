"""Fixed-membership forward KF vs RTS development comparison."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from kalman import apply
from plot_stage10 import load
from slot_bridge import rollout
from stage10 import attribution, stage_case
from unknown_iterate import variable_scene

START = 10010000
CASE = START+3

def plot_measurements(reports,t,src,truth,output):
    # Group sign-equivalent projections for visualization only. The classifier
    # still receives unordered raw tuples, without these view labels.
    row=np.stack([r.J[0,:2] for r in reports])
    sign=np.where(row[:,0]<0.,-1.,1.)
    j=row*sign[:,None]
    z=np.array([r.z[0] for r in reports])*sign
    keys,grp=np.unique(j.round(9),axis=0,return_inverse=True)
    fig,axes=plt.subplots(len(keys),1,figsize=(9,1.65*len(keys)+.55),sharex=True,layout='constrained',squeeze=False)
    query=np.linspace(0,50,200)
    xs=truth(query)
    for i,a in enumerate(axes[:,0]):
        here=grp==i
        curves=xs@keys[i]
        for k in range(xs.shape[1]):
            m=here&(src==k)
            a.plot(query,curves[:,k],color=f'C{k}',alpha=.38,lw=.9)
            a.scatter(t[m],z[m],s=13,color=f'C{k}')
        fake=here&(src<0)
        a.scatter(t[fake],z[fake],marker='x',s=21,color='.3')
        a.set_ylabel(f'Scalar z')
        a.set_title(f'View {i+1}: J = [{keys[i,0]:.2f}, {keys[i,1]:.2f}, 0, 0]',loc='left',fontsize=9)
        a.grid(alpha=.15)
    axes[-1,0].set_xlabel('Time (s)')
    fig.suptitle('Raw reports by projection · Color is true vehicle · Gray × is false alarm')
    fig.savefig(output,dpi=160)
    plt.close(fig)


@torch.inference_mode()
def audit(checkpoint,output):
    model,_=load(checkpoint)
    stats={}
    fig,ax=plt.subplots(1,2,figsize=(9,4.7),layout='constrained')
    for seed in range(START,START+64):
        n=seed%4
        if n==0:continue
        b,raw,h,y=stage_case(seed,fraction=.10,wrong_tracks=True)
        _,src,path=variable_scene(seed,n)
        if hasattr(model,'predict_partition'):
            pred=model.predict_partition(raw,h)
        else:
            _,pred=rollout(model,b,raw,h,passes=1)
            pred=pred.masked_fill(pred==12,-1)
        t=np.asarray([r.time for r in b]); truth=path(t)[np.arange(len(t)),src.clip(0)]
        pal={int(y[src==k][0]):f'C{k}' for k in range(n)}
        for i,(name,l) in enumerate((('Correct associations',y.masked_fill(y==12,-1)),('Repaired associations',pred))):
            labels=l.numpy()
            forward,ready,_,smooth=apply(b,[np.full(len(r.z),.004) for r in b],labels,return_rts=True)
            matched,*_=attribution(labels,y.numpy(),12,pred_clutter=-1)
            real=ready&(src>=0)
            wrong=real&(matched!=y.numpy())
            result=stats.setdefault(name,{'n':0,'wrong_label':0,'forward':[],'rts':[]})
            result['n']+=int(real.sum());result['wrong_label']+=int(wrong.sum())
            for j,(mode,states) in enumerate((('forward',forward),('rts',smooth))):
                err=np.linalg.norm(states[:,:2]-truth,axis=1)
                result[mode].extend(err[real])
                if seed!=CASE or mode!='rts':continue
                a=ax[i]
                for v in path(np.linspace(0,50,200)).transpose(1,0,2):
                    a.plot(*v.T,'--',c='.6',lw=1)
                for lab in np.unique(labels[labels>=0]):
                    ix=np.flatnonzero((labels==lab)&ready);ix=ix[t[ix].argsort()]
                    if len(ix):a.plot(*states[ix,:2].T,'.-',color=pal.get(int(matched[ix[0]]),'.4'),ms=3,lw=.9)
                if wrong.any():a.scatter(*states[wrong,:2].T,marker='x',c='red',zorder=4)
                a.set_title(name)
                a.set(aspect='equal',xlabel='x',ylabel='y')
        if seed==CASE:
            plot_measurements(b,t,src,path,output.with_name('raw_measurements.png'))
            ranges=path(np.linspace(0,50,200))
            for a in ax.flat:
                a.set(xlim=(ranges[:,:,0].min()-.15,ranges[:,:,0].max()+.15),
                      ylim=(ranges[:,:,1].min()-.15,ranges[:,:,1].max()+.15))
    for row in stats.values():
        for mode in ('forward','rts'):
            d=np.asarray(row[mode])
            row[mode]=dict(rmse=float(np.sqrt((d*d).mean())),
                           p95=float(np.percentile(d,95)),maximum=float(d.max()))
    output.with_suffix('.json').write_text(json.dumps(dict(start=START,count=64,stat=stats),indent=2))
    fig.suptitle('RTS tracks · Same measurements and Q/R · Dashed lines are truth')
    fig.savefig(output,dpi=160)
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();torch.set_num_threads(2)
    print(json.dumps(audit(a.checkpoint,a.output),indent=2))


def grid_states(reports, noise, labels, grid, motion):
    """Evaluate the forward and optional RTS states on identical timestamps.

    Zero-information probes request states inside each original support run.
    They never carry a measurement or bridge a gap at which apply would reset.
    """
    from core import Report
    tracks = {}
    for label in np.unique(labels[labels>=0]):
        ix = np.flatnonzero(labels==label)
        ix = ix[np.argsort([reports[i].time for i in ix],kind='stable')]
        times = np.array([reports[i].time for i in ix])
        forward = np.full((len(grid),2),np.nan)
        smooth = forward.copy()
        for group in np.split(ix,np.flatnonzero(np.diff(times)>30)+1):
            mask=(grid>=reports[group[0]].time)&(grid<=reports[group[-1]].time)
            selected=np.flatnonzero(mask)
            if not len(selected):continue
            zero=np.zeros((1,reports[group[0]].J.shape[1]))
            b=[reports[i] for i in group]+[Report(grid[k],np.zeros(1),zero) for k in selected]
            r=[noise[i] for i in group]+[np.ones(1)]*len(selected)
            f,_,_,s=apply(b,r,np.zeros(len(b),dtype=int),motion=motion,return_rts=True)
            forward[mask]=f[len(group):,:2];smooth[mask]=s[len(group):,:2]
        tracks[label]=(forward,smooth)
    return tracks
