"""Count actual detections and compare common reports without truth-colored raw points."""
import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from audit_maneuver import angles
from audit_rts import apply,grid_states
from maneuver import GRID,MOTION,scene as legacy
from plot_stage10 import load
from rate_scene import DEV,scene
from stage10 import attribution

OUT=Path(__file__).parent/'rate_diagnosis'


def native(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,(np.integer,np.floating)):return value.item()
    raise TypeError(type(value))


def prior_report(out):
    text=['# Earlier training checks and realized rates','',
          'Every 400-step validation used the same 24 three-car maneuver scenes with 237 corrupted reports. Each cell gives repairs / mixed real reports / severe wrong-vehicle reports. Severity uses all forward-ready real reports and the existing 0.36 position-error bound.','',
          '| Step | Continued original | Derivative | Rival head |','|---:|---:|---:|---:|']
    logs={};root=Path(__file__).parent
    for arm in ('control','derivative','rival'):
        rows=[json.loads(l) for l in (root/f'maneuver_{arm}_run/checks.jsonl').read_text().splitlines()]
        logs[arm]=[(v['step'],v['hard']['mixed_corruption']['3']['recovered'],v['hard']['mixed_corruption']['3']['mixed'],
                    v['tails']['3']['wrong_severe'],v['tails']['3']['severe']) for v in rows]
    for i in range(10):
        text.append('| '+str(logs['control'][i][0])+' | '+' | '.join(' / '.join(map(str,a[i][1:4])) for a in logs.values())+' |')
    text+=['','Control and derivative used the same fresh scenes. Rival trained only a new decision head using frozen components and fresh scenes. All stopped at the 4,000-step budget.']
    cases={}
    for seed in (16000003,16000067):
        b,_,_,_,src,_,_,info=legacy(seed,metadata=True)
        keys=sorted({tuple(np.round(row*np.sign(row[0]),10)) for r in b for row in r.J})
        cases[seed]=[]
        text+=['',f'## Scene {seed}','','True report rates use the full 50 s observation window. V1–V4 follow the top-to-bottom plot order. A two-row report can contribute to two views. The simulator has no separately recoverable physical source IDs.','',
        '| Car | Reports | Reports/s | V1 rows/s | V2 | V3 | V4 | Median interval (s) | Largest interval (s) | Programmed outage (s) |','|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for c in range(3):
            bs=[r for r,s in zip(b,src) if s==c]
            ts=np.sort([r.time for r in bs]);counts=Counter(tuple(np.round(j*np.sign(j[0]),10)) for r in bs for j in r.J)
            rates=np.array([counts[key]/50 for key in keys]);gap=info['gaps'][c]
            cases[seed].append(dict(reports=len(bs),rate=len(bs)/50,rows_hz=rates,programmed_outage=gap,
                observed_span=[ts[0],ts[-1]],median_dt=np.median(np.diff(ts)),max_dt=np.diff(ts).max()))
            text.append(f'| {c+1} | {len(bs)} | {len(bs)/50:.2f} | '+' | '.join(f'{v:.2f}' for v in rates)+
                    f' | {np.median(np.diff(ts)):.2f} | {np.diff(ts).max():.2f} | {gap[0]:.2f}–{gap[1]:.2f} |')
    text+=['','There was no configured Pd or opportunity cadence in either old plot. Times were sampled without replacement from a 0.25 s grid outside each car’s outage.']
    (out/'previous_checks_and_rates.md').write_text('\n'.join(text)+'\n')
    (out/'previous_checks_and_rates.json').write_text(json.dumps(dict(checks=logs,scenes=cases),default=native,indent=2))


def counts(y,p,h,subset):
    y=y.numpy();h=h.numpy()
    good=(attribution(p,y,12,pred_clutter=-1)[0]==y)&(y!=12)
    real=(y!=12)&subset;bad=(y!=h)&real
    return Counter(real=int(real.sum()),bad=int(bad.sum()),fixed=int((bad&good).sum()),wrong=int((bad&(h!=12)).sum()),
        wrong_fixed=int((bad&(h!=12)&good).sum()),unassigned=int((bad&(h==12)).sum()),unassigned_fixed=int((bad&(h==12)&good).sum()),
        mixed=int((real&(p>=0)&~good).sum()),false_admitted=int(((y==12)&(p>=0)&subset).sum()),
        lost=int((real&(y==h)&~good).sum()))


def raw_rts_plot(configs,seed,out):
    num=len(configs[0][0][-1]['operators'])
    fig=plt.figure(figsize=(13,3+2.1*num),layout='constrained')
    subs=fig.subfigures(1,2,width_ratios=[1,1])
    # One non-localizing operator per raw axis, identical across rate arms.
    for (data,p,name),sub in zip(configs,subs):
        b,x,h,y,src,states,noise,info=data;k=states.shape[1]
        ax=sub.subplots(num+1,1,gridspec_kw={'height_ratios':[1]*num+[2]})
        for j,a in enumerate(ax[:-1]):
            ix=np.flatnonzero(info['view']==j)
            a.scatter([b[i].time for i in ix],[b[i].z[0] for i in ix],s=9,color='.13')
            a.set_xlim(0,50)
            both=[r.z[0] for (ds,_,_) in configs for r,v in zip(ds[0],ds[-1]['view']) if v==j]
            lo,hi=min(both),max(both);a.set_ylim(lo-.04*(hi-lo),hi+.04*(hi-lo))
            a.set_ylabel('Raw z');a.set_title(f'Projection {j+1} · all reports',fontsize=10)
            a.grid(alpha=.15);a.set_xlabel('Time (s)')
        a=ax[-1];labs=np.where(y.numpy()==12,-1,y.numpy())
        maps=attribution(p,y.numpy(),12,pred_clutter=-1)[0]
        for i in range(k):a.plot(*states[:,i,:2].T,'--',c=f'C{i}',lw=2,alpha=.54)
        for ids,sty in [(labs,':'),(p,'-')]:
            tracks=grid_states(b,noise,ids,GRID,MOTION)
            for lab,(_,sm) in tracks.items():
                cars=src[(ids==lab)&(src>=0)];color=f'C{np.bincount(cars).argmax()}' if len(cars) else '.4'
                a.plot(*sm.T,sty,color=color,lw=1.2)
            if sty=='-':
                for i in np.flatnonzero((p>=0)&((maps!=y.numpy())|(src<0))):
                    q=round(b[i].time/.25);pos=tracks[p[i]][1][q]
                    a.scatter(*pos,c='crimson' if src[i]>=0 else 'purple',marker='x' if src[i]>=0 else '+',s=45,zorder=5)
                    if src[i]>=0:a.plot(*np.stack([pos,states[q,src[i],:2]]).T,':',c='crimson')
        a.set(aspect='equal',xlabel='x',ylabel='y',title='Truth dashed · correct RTS dotted · repaired RTS solid')
        agg = int((src>=0).sum())/(50*k)
        sub.suptitle(f'{name} · {agg/num:.2f} Hz per sensor/car · {agg:.2f} Hz per car')
    # Identical XY limits, including error excursions in either arm.
    axes=[s.axes[-1] for s in subs]
    xlims=[a.get_xlim() for a in axes];ylims=[a.get_ylim() for a in axes]
    for a in axes:a.set(xlim=(min(x[0] for x in xlims),max(x[1] for x in xlims)),
                       ylim=(min(x[0] for x in ylims),max(x[1] for x in ylims)))
    fig.suptitle(f'Scene {seed} · uncolored raw measurements including clutter · red × wrong vehicle · purple + admitted clutter')
    fig.savefig(out,dpi=145);plt.close(fig)


@torch.inference_mode()
def run(path,out,start=DEV,count=96):
    model,meta=load(path);torch.set_num_threads(1)
    tabs={};rates={};cases=[];fixed=None;worst=-1.;worst_data=None
    for seed in range(start,start+count):
        n=seed%4
        configs=[]
        for name,rich in [('Lower rate',False),('Rich',True)]:
            data=scene(seed,rich=rich,metadata=True)
            b,x,h,y,src,states,noise,info=data
            p=model.predict_partition(x,h).numpy()
            configs.append((data,p,name))
            stat=tabs.setdefault(name,{}).setdefault(str(n),Counter())
            stat.update(counts(y,p,h,np.ones(len(y),bool)))
            r=rates.setdefault(name,Counter());r.update(car_seconds=50*n,true_reports=int((src>=0).sum()),
                offered=int(info['offered'].sum()),eligible=int(info['eligible'].sum()),source_car_seconds=50*n*len(info['operators']))
            if n:
                _,ready,_,sm=apply(b,noise,p,return_rts=True,motion=MOTION);tick=np.array([round(v.time/.25) for v in b])
                err=np.linalg.norm(sm[:,:2]-states[tick,src.clip(0),:2],axis=1);ok=ready&(src>=0)
                wrong=(p>=0)&(src>=0)&(attribution(p,y.numpy(),12,pred_clutter=-1)[0]!=y.numpy())
                severe=ok&(err>.36)
                stat.update(ready=int(ok.sum()),severe=int(severe.sum()),wrong_severe=int((wrong&severe).sum()),severe_scenes=int(severe.any()),scenes=1)
                if rich and n==3 and wrong.any():
                    e=float(np.nanmax(err[wrong]))
                    if e>worst:worst=e;worst_data=(seed,configs)
        low,p0,_=configs[0];high,p1,_=configs[1]
        ids=low[-1]['master_indices']
        for label,p in [('Common lower',p0),('Common rich',p1)]:
            s=tabs.setdefault(label,{}).setdefault(str(n),Counter())
            s.update(counts(low[3],p,low[2],np.ones(len(p),bool)) if label=='Common lower'
                     else counts(high[3],p,high[2],np.isin(np.arange(len(p)),ids)))
        orig=legacy(seed);po=model.predict_partition(orig[1],orig[2]).numpy()
        tabs.setdefault('Legacy',{}).setdefault(str(n),Counter()).update(counts(orig[3],po,orig[2],np.ones(len(po),bool)))
        if n==3:
            cases.append(dict(seed=seed,lower=tabs_for(low,p0),rich=tabs_for(high,p1),
                              common_rich=counts(high[3],p1,high[2],np.isin(np.arange(len(p1)),ids))))
        if n==3 and fixed is None and any(np.any(mask&(abs(a)>=np.pi/4)) for a,mask in (angles(high[5][:,c,:2]) for c in range(n))):
            fixed=seed;raw_rts_plot(configs,seed,out.with_suffix('.png'))
            fixed_rates={}
            for data,_,label in configs:
                b,_,_,_,src,*_,info=data
                fixed_rates[label]=dict(rates_by_view_car=[[int(((src==c)&(info['view']==v)).sum())/50 for c in range(n)] for v in range(len(info['operators']))],
                    median_interval=[float(np.median(np.diff(np.sort([bb.time for bb,s in zip(b,src) if s==c])))) for c in range(n)],
                    longest_interval=[float(np.diff(np.sort([bb.time for bb,s in zip(b,src) if s==c])).max()) for c in range(n)],
                    offered=info['offered'],eligible=info['eligible'],period=info['period'],gaps=info['gaps'])
    if worst_data:raw_rts_plot(worst_data[1],worst_data[0],out.with_name(out.stem+'_worst.png'))
    result=dict(start=start,count=count,step=meta['step'],variant=meta['variant'],fixed=fixed,fixed_rates=fixed_rates,
                worst_seed=worst_data[0] if worst_data else None,worst=worst,tables=tabs,rates=rates,three_car_cases=cases)
    out.write_text(json.dumps(result,default=native,indent=2))
    print(meta['variant'],fixed,[(k,v['3']['fixed'],v['3']['bad'],v['3']['mixed']) for k,v in tabs.items()],rates)


def tabs_for(data,p):
    return counts(data[3],p,data[2],np.ones(len(p),bool))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('checkpoint',type=Path);a.add_argument('output',type=Path)
    args=a.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True);prior_report(args.output.parent)
    run(args.checkpoint,args.output)
