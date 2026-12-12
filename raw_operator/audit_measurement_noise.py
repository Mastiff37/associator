"""Paired genuine-measurement noise intervention at 15% three-way corruption."""
import argparse,json,secrets
from pathlib import Path
import numpy as np
import torch
from audit_scored_iteration import model_from,match_for_reports
from audit_rts import grid_states
from audit_threeway import stage,summarize
from maneuver import GRID,MOTION
from scored_iteration import roll
from sensor_audit import save,rates
from sensor_scene import draw
from threeway_scene import scene
from tracklet_rms import oracle_paths
from independent_plots import COLORS


def errors(d):
    b,_,_,_,src,states,_,_=d
    ix=np.flatnonzero(src>=0)
    expected=np.array([(b[i].J@states[round(b[i].time/.25),src[i],:4]).item() for i in ix])
    return ix,np.array([b[i].z.item() for i in ix])-expected


def verify_pair(lo,hi):
    for i in (2,3,4,5):np.testing.assert_array_equal(lo[i],hi[i])
    assert lo[-1]['changes']==hi[-1]['changes']
    for key in ('view','operators','active','clutter_kind','offered','eligible'):np.testing.assert_array_equal(lo[-1][key],hi[-1][key])
    for a,b in zip(lo[0],hi[0]):
        assert a.time==b.time;np.testing.assert_array_equal(a.J,b.J)
    for i in np.flatnonzero(lo[4]<0):np.testing.assert_array_equal(lo[0][i].z,hi[0][i].z)
    _,x=errors(lo);_,y=errors(hi);np.testing.assert_allclose(y,1.5*x,atol=3e-14,rtol=1e-10)
    for d,sd in ((lo,.004),(hi,.006)):
        assert all(np.all(v==sd) for v in d[6])
    return dict(n=len(x),ss=float(x@x),high_ss=float(y@y))


def car_curves(d,p):
    sm=grid_states(d[0],d[6],p,GRID,MOTION)
    mapped=match_for_reports(p,d[4])
    bycar={}
    for c in range(d[5].shape[1]):
        groups=[g for g,v in mapped.items() if v==c and g in sm]
        if groups:bycar[c]=sm[max(groups,key=lambda g:int((p==g).sum()))][1]
    return bycar


def same_support(lo,hi,ps,refs):
    curves=[car_curves(d,p) for d,p in zip((lo,hi),ps)]
    rows=[]
    for c in range(lo[5].shape[1]):
        if any(c not in v for v in curves) or any(c not in v for v in refs):continue
        paths=[curves[0][c],refs[0][c][1],curves[1][c],refs[1][c][1]]
        valid=np.isfinite(np.stack(paths)).all((0,2));truth=lo[5][valid,c,:2]
        if not valid.any():continue
        sse=[float(np.square(v[valid]-truth).sum()) for v in paths]
        rows.append(dict(car=c,n=int(valid.sum()),sse=sse,association_distance=[float(np.square(paths[i][valid]-paths[i+1][valid]).sum()) for i in (0,2)]))
    return rows


def plot_residuals(lo,hi,out):
    import matplotlib.pyplot as plt
    nrows=(len(hi[-1]['operators'])+1)//2
    fig,axs=plt.subplots(nrows,2,figsize=(12,3*nrows+.85),squeeze=False,sharey=True)
    for v,ax in enumerate(axs.flat):
        if v>=len(hi[-1]['operators']):ax.set_visible(False);continue
        for d,c,marker,label in [(lo,'#83888e','o','Original SD .004'),(hi,'#0072b2','|',f"Plotted SD {hi[-1]['measurement_sd']:.3f}")]:
            ix,delta=errors(d);keep=(d[-1]['view'][ix]==v)&(d[4][ix]==0)
            tt=np.array([d[0][i].time for i in ix[keep]])
            ax.scatter(tt,delta[keep],s=28 if marker=='|' else 12,c=c,marker=marker,label=label)
        ax.axhline(0,c='black',lw=.8);ax.set_title(f'Sensor {v+1}',loc='left');ax.grid(alpha=.15);ax.set_xlabel('Elapsed seconds');ax.set_ylabel('Measured z minus noiseless z')
    axs[0,0].legend(frameon=False);fig.suptitle('Car 1 measurement noise at its actual report times',fontsize=18)
    fig.tight_layout(rect=(0,0,1,.93));fig.savefig(out,dpi=145,bbox_inches='tight');plt.close(fig)


@torch.inference_mode()
def audit(check,out,count=96,control=None):
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=True)
    spec=out/'protocol.json'
    if not spec.exists():save(spec,dict(root=secrets.randbits(30),count=count,checkpoint=str(check),control=str(control)))
    proto=json.loads(spec.read_text());assert proto['count']==count and proto['checkpoint']==str(check) and proto['control']==str(control)
    models={'model':model_from(check)[0]}
    if control:models['control']=model_from(control)[0]
    rows=[]
    for seed in draw(proto['root'],7,0,count):
        path=out/f'scene_{seed}.json'
        if path.exists():rows.append(json.loads(path.read_text()));continue
        ds=[scene(seed,.15,measurement_sd=v) for v in (.004,.006)]
        refs=[oracle_paths(d) for d in ds]
        row=dict(seed=seed,pair=verify_pair(*ds),sampling=rates(ds[0])[0])
        for arm,m in models.items():
            parts=[]
            for k,d,oracle in zip(('low','high'),ds,refs):
                ps,es,_=roll(m,d,2);parts.append(ps[-1]);row[arm+k]=[stage(d,p,e,oracle) for p,e in zip(ps,es)]
            row[arm+'paired']=same_support(*ds,parts,refs)
        save(path,row);rows.append(row)
    summary={}
    for arm in models:
        a,b=[summarize(rows,arm+v) for v in ('low','high')];trs=[car for r in rows for car in r[arm+'paired']]
        n=sum(c['n'] for c in trs)
        summary[arm]=dict(low=a,high=b,common_epochs=n,common_cars=len(trs),common_rms=np.sqrt(np.sum([c['sse'] for c in trs],axis=0)/n),
            oracle_distance=np.sqrt(np.sum([c['association_distance'] for c in trs],axis=0)/n),
            new_flags=sum(len(set(r[arm+'high'][-1]['broken'])-set(r[arm+'low'][-1]['broken'])) for r in rows),
            cleared_flags=sum(len(set(r[arm+'low'][-1]['broken'])-set(r[arm+'high'][-1]['broken'])) for r in rows))
    n=sum(r['pair']['n'] for r in rows)
    summary['residual_rms']=[np.sqrt(sum(r['pair'][k] for r in rows)/n) for k in ('ss','high_ss')]
    summary['n']=n;save(out/'summary.json',summary)
    print('paired draw',proto['root'],[(a,summary[a]['common_rms'],summary[a]['new_flags'],summary[a]['cleared_flags']) for a in models],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);p.add_argument('out',type=Path);p.add_argument('--count',type=int,default=96);p.add_argument('--control',type=Path)
    a=p.parse_args();audit(a.checkpoint,a.out,a.count,a.control)
