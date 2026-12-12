"""Same-report, same-grid RTS and raw measurement checks on maneuver development cases."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from audit_rts import apply, grid_states
from maneuver import scene, GRID, MOTION, DEV
from plot_stage10 import load
from stage10 import attribution


def angles(points):
    # Compare consecutive 5 s displacement vectors sampled on a shared grid.
    vec=points[20:]-points[:-20]
    a,b=vec[:-20],vec[20:]
    ang=np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],(a*b).sum(1))
    return ang,(np.linalg.norm(a,axis=1)>.02)&(np.linalg.norm(b,axis=1)>.02)


def pick_case(start=DEV):
    for seed in range(start+3,start+96,4):
        states=scene(seed)[5]
        for car in range(3):
            delta,ok=angles(states[:,car,:2])
            if np.any(ok&(np.abs(delta)>=np.pi/4)):return seed
    raise ValueError('No qualifying representative turn')


def draw(case,tracks,labels,out):
    seed,b,y,src,states,noise=case
    predicted=labels['Repaired']
    matched=attribution(predicted,y,12,pred_clutter=-1)[0]
    errors=(src>=0)&(predicted>=0)&(matched!=y)
    promoted=(src<0)&(predicted>=0)
    rows={}
    for i,r in enumerate(b):
        for z,j in zip(r.z,r.J):
            sign=1 if j[0]>0 else -1
            key=tuple(np.round(sign*j,10))
            rows.setdefault(key,[]).append((r.time,z,i,sign))
    fig=plt.figure(figsize=(13.7,max(8.2,1.63*len(rows))),layout='constrained')
    left,right=fig.subfigures(1,2,width_ratios=[1,1.25])
    axes=left.subplots(2,1,sharex=True,sharey=True)
    t=np.array([r.time for r in b]);idx=np.rint(t/.25).astype(int)
    colors=plt.get_cmap('tab10')
    for ax,name in zip(axes,('Correct','Repaired')):
        for car in range(states.shape[1]):ax.plot(*states[:,car,:2].T,'--',color=colors(car),lw=1.2,alpha=.7)
        for lab,(_,smooth) in tracks[name].items():
            members=src[(labels[name]==lab)&(src>=0)]
            color=colors(np.bincount(members).argmax()) if len(members) else '.4'
            ax.plot(*smooth.T,color=color,lw=1.6)
        if name=='Repaired':
            for i in np.flatnonzero(errors|promoted):
                pos=tracks[name][predicted[i]][1][idx[i]]
                ax.scatter(*pos,c='crimson',marker='x',s=55,zorder=6)
                if errors[i]:ax.plot(*np.stack((states[idx[i],src[i],:2],pos)).T,':',c='crimson')
        ax.set(aspect='equal',xlabel='x (simulator units)',ylabel='y',title=f'{name} assignments · RTS')
        ax.grid(alpha=.18)
    raw_axes=right.subplots(len(rows),1,sharex=True,squeeze=False)[:,0]
    for ax,(j,values) in zip(raw_axes,sorted(rows.items())):
        # Actual signed z is plotted verbatim. ± signs refer to the full
        # raw Jacobian only for this diagnostic display.
        for tt,z,i,sign in values:
            col=colors(src[i]) if src[i]>=0 else '.45'
            ax.scatter(tt,z,c=[col],s=18,marker=('o' if sign>0 else '^') if src[i]>=0 else 'x')
            if errors[i] or promoted[i]:ax.scatter(tt,z,edgecolors='crimson',facecolors='none',s=65,linewidths=1.3)
        ax.set_ylabel('raw z')
        ax.set_title('J = ±['+', '.join(f'{v:.2f}' for v in j)+']',loc='left',fontsize=9)
        ax.grid(alpha=.15)
    raw_axes[-1].set_xlabel('Report time (s)')
    fig.suptitle(f'Scene {seed} · matched PVA RTS and original measurements\n'
                 f'Dashed = truth, solid = RTS · color = true vehicle (gray = clutter) · circles/triangles = ±J\n'
                 f'Red marks = {int(errors.sum())} wrong-vehicle reports and {int(promoted.sum())} admitted false alarms',fontsize=12)
    fig.savefig(out,dpi=145);plt.close(fig)


@torch.inference_mode()
def run(path,out,independent=False):
    model,meta=load(path)
    start,count=DEV,96
    if independent:
        from train_maneuver import validate
        if meta.get('phase')!='validation_gate' or meta.get('hits',0)<3:
            raise SystemExit('Independent maneuver suites are locked.')
        start,easy={'maneuver-derivative':(17000000,17100000),
                    'maneuver-control':(17200000,17300000),
                    'maneuver-rival':(21000000,21100000)}[meta['variant']]
        count=512
        official=validate(model,start,easy,count)
        out.with_name(out.stem+'_official.json').write_text(json.dumps(official,indent=2))
    fixed=pick_case(start)
    metrics={};meta_stats=dict(tracks=0,turns=0,straight_speed_change=0,overlapping_rows=0,multi_rows=0)
    noise_z=[];white=[];cases={};paired=[];fixed_paired=[];worst_wrong=None;turn_cases={}
    f,q=MOTION.transition(.25);chol=np.linalg.cholesky(q)
    for seed in range(start,start+count):
        b,raw,h,y,src,states,noise=scene(seed)
        n=seed%4
        if not n:continue
        y=y.numpy();pred=model.predict_partition(raw,h).numpy()
        labels={'Correct':np.where(y==12,-1,y),'Repaired':pred}
        idx=np.array([int(round(r.time/.25)) for r in b])
        xy=states[idx,src.clip(0),:2]
        white.extend(np.linalg.solve(chol,(states[1:]-states[:-1]@f.T).reshape(-1,6).T).T)
        for i,r in enumerate(b):
            if src[i]<0:continue
            z=states[idx[i],:,:4]@r.J.T
            noise_z.extend((r.z-z[src[i]])/noise[i])
            if n>1:
                other=np.delete(z,src[i],axis=0)
                meta_stats['overlapping_rows']+=int((np.min(abs(other-z[src[i]]),axis=0)<2*noise[i]).sum())
                meta_stats['multi_rows']+=len(r.z)
        for car in range(n):
            delta,ok=angles(states[:,car,:2]);sp=np.linalg.norm(states[:,car,2:4],axis=1)
            a,b_speed,c=sp[:-40],sp[20:-20],sp[40:]
            meta_stats['tracks']+=1
            meta_stats['turns']+=int(np.any(ok&(abs(delta)>=np.pi/4)))
            change=np.maximum.reduce([a,b_speed,c])-np.minimum.reduce([a,b_speed,c])
            meta_stats['straight_speed_change']+=int(np.any(ok&(abs(delta)<np.pi/36)&(change>.005)))
        tracks={};scene_result={}
        for name,labs in labels.items():
            grids=grid_states(b,noise,labs,GRID,MOTION);tracks[name]=grids
            fw,ready,_,sm=apply(b,noise,labs,return_rts=True,motion=MOTION)
            mapped=attribution(labs,y,12,pred_clutter=-1)[0]
            good=ready&(src>=0);wrong=(labs>=0)&(src>=0)&(mapped!=y)
            errs=np.linalg.norm(sm[:,:2]-xy,axis=1)
            details=dict(ready=int(good.sum()),wrong=int(wrong.sum()),wrong_severe=int((good&wrong&(errs>.36)).sum()),severe=int((good&(errs>.36)).sum()))
            scene_result[name]=details
            for tag,est in [('forward',fw),('RTS',sm)]:
                d=metrics.setdefault(name+' '+tag,dict(report_errors=[],bend_errors=[],turn_ratio=[],jitter=[],**{k:0 for k in details}))
                mode_error=np.linalg.norm(est[:,:2]-xy,axis=1)
                for k,v in details.items():
                    if k=='severe':v=int((good&(mode_error>.36)).sum())
                    if k=='wrong_severe':v=int((good&wrong&(mode_error>.36)).sum())
                    d[k]+=v
                d['report_errors'].extend(np.linalg.norm(est[good,:2]-xy[good],axis=1))
                for lab,curves in grids.items():
                    members=src[(labs==lab)&(src>=0)]
                    if not len(members):continue
                    car=int(np.bincount(members).argmax())
                    pts=curves[tag=='RTS'];tru=states[:,car,:2]
                    da,ok=angles(tru);ea,_=angles(pts)
                    sel=ok & np.isfinite(ea) & (abs(da)>=np.pi/4)
                    d['bend_errors'].extend(abs(np.angle(np.exp(1j*(ea[sel]-da[sel]))))*180/np.pi)
                    d['turn_ratio'].extend(abs(ea[sel]/da[sel]))
                    delta=np.diff(pts-tru,n=2,axis=0)/.25**2
                    d['jitter'].extend(np.linalg.norm(delta[np.isfinite(delta).all(1)],axis=1))
        # Use exactly the same grid windows for the correct and repaired bend
        # comparison. Choose the largest recovered fragment only for this audit.
        for car in range(n):
            refid=y[np.flatnonzero(src==car)[0]]
            opts=[]
            for lab in tracks['Repaired']:
                own=src[(labels['Repaired']==lab)&(src>=0)]
                if len(own) and np.bincount(own).argmax()==car:
                    opts.append((int((own==car).sum()),lab))
            if not opts:continue
            oracle=tracks['Correct'][refid][1];repaired=tracks['Repaired'][max(opts)[1]][1]
            at,ok=angles(states[:,car,:2]);ac,_=angles(oracle);ar,_=angles(repaired)
            sel=ok & (abs(at)>=np.pi/4) & np.isfinite(ac) & np.isfinite(ar)
            errors=np.stack((np.abs(np.angle(np.exp(1j*(ac[sel]-at[sel])))),
                             np.abs(np.angle(np.exp(1j*(ar[sel]-at[sel]))))),1)*180/np.pi
            for kind,score in [('largest_oracle_bend_error',errors[:,0]),
                               ('largest_excess_repaired_bend_error',errors[:,1]-errors[:,0])]:
                if not len(score):continue
                j=int(np.argmax(score));value=float(score[j])
                if kind in turn_cases and value<=turn_cases[kind]['selection_value_deg']:continue
                k=np.flatnonzero(sel)[j];t0,t1=GRID[k],GRID[k+40]
                def support(mask):
                    inside=[r for r,take in zip(b,mask) if take and t0<=r.time<=t1]
                    return dict(reports=len(inside),largest_unobserved_interval=float(np.diff(
                       np.sort(np.r_[t0,[r.time for r in inside],t1])).max()),
                       operator_rank=int(np.linalg.matrix_rank(np.vstack([r.J for r in inside]))) if inside else 0)
                repair_lab=max(opts)[1]
                turn_cases[kind]=dict(seed=seed,vehicle=car+1,interval=[t0,t1],selection_value_deg=value,
                    true_deg=float(np.rad2deg(at[k])),correct_deg=float(np.rad2deg(ac[k])),
                    repaired_deg=float(np.rad2deg(ar[k])),correct_support=support(src==car),
                    repaired_support=support(pred==repair_lab),wrong_in_repaired_group=int(((pred==repair_lab)&(src!=car)).sum()))
            paired.extend(errors)
            if seed==fixed:fixed_paired.extend(errors)
        wrong=(pred>=0)&(src>=0)&(attribution(pred,y,12,pred_clutter=-1)[0]!=y)
        if wrong.any():
            values=[np.linalg.norm(tracks['Repaired'][pred[i]][1][idx[i]]-xy[i]) for i in np.flatnonzero(wrong)]
            largest=float(max(values))
            if worst_wrong is None or largest>worst_wrong[0]:
                worst_wrong=(largest,seed,(seed,b,y,src,states,noise),tracks,labels)
        if seed==fixed:draw((seed,b,y,src,states,noise),tracks,labels,out.with_suffix('.png'))
        cases[seed]=scene_result
    for d in metrics.values():
        e=np.array(d.pop('report_errors'));j=np.array(d.pop('jitter'))
        d.update(rms=float(np.mean(e**2)**.5),p95=float(np.quantile(e,.95)),maximum=float(e.max()),
                 bend_median_deg=float(np.median(d.pop('bend_errors'))),median_turn_ratio=float(np.median(d.pop('turn_ratio'))),
                 curvature_error_rms=float(np.mean(j**2)**.5))
    if worst_wrong is not None:
        draw(worst_wrong[2],worst_wrong[3],worst_wrong[4],out.with_name(out.stem+'_identity_case.png'))
    w=np.array(white)
    result=dict(start=start,count=count,step=meta['step'],representative=fixed,metrics=metrics,motion=meta_stats,
                measurement_standardized_sd=float(np.std(noise_z)),whitened_q_diag=np.var(w,axis=0).tolist(),cases=cases)
    result['turn_cases']=turn_cases
    result['paired_bend_windows']=len(paired)
    result['paired_bend_median_deg']=np.median(paired,axis=0).tolist() if paired else []
    result['fixed_bend_median_deg']=np.median(fixed_paired,axis=0).tolist() if fixed_paired else []
    result['worst_wrong_rts']={'seed':worst_wrong[1],'error':worst_wrong[0]} if worst_wrong else None
    out.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='cases'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--independent',action='store_true')
    args=p.parse_args();torch.set_num_threads(1);run(args.checkpoint,args.output,args.independent)
