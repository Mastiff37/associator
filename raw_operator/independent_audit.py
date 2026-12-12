"""Fresh rich-only scenes, with wrong reports traced across actually observed views."""
from collections import Counter
from pathlib import Path
import argparse
import secrets
import numpy as np
import torch
from maneuver import MOTION
from sensor_scene import independent_scene,draw
from sensor_audit import apply,save,metrics,rates,load
from independent_plots import inspect_scene,diagnose,render
from audit_maneuver import angles

BASE=Path(__file__).parent/'sensor_local_run/resume.pt'


@torch.inference_mode()
def run(models,seeds):
    cases=[]
    for seed in seeds:
        data=independent_scene(seed)
        b,x,h,y,src,states,noise,info=data
        oracle=apply(b,noise,np.where(y.numpy()==12,-1,y.numpy()),return_rts=True,motion=MOTION) if seed%4 else None
        totals,_=rates(data)
        row=dict(seed=seed,n=seed%4,totals=totals)
        for name,model in models.items():
            p,d,w,c=inspect_scene(model,data)
            row[name]=dict(stats=metrics(data,p,oracle),events=diagnose(data,p,d,w))
        row['turn']=any(np.any(mask&(abs(a)>=np.pi/4)) for a,mask in (angles(q[:,:2]) for q in states.transpose(1,0,2)))
        cases.append(row)
    return cases


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--candidate',type=Path);a.add_argument('--baseline',type=Path,default=BASE);a.add_argument('--count',type=int,default=96)
    args=a.parse_args();root=secrets.randbits(30);torch.set_num_threads(1)
    models={'baseline':load(args.baseline)[0]}
    if args.candidate:models['peer']=load(args.candidate)[0]
    rows=run(models,draw(root,12,0,args.count));challenge=next((r for r in rows if r['turn'] and r['n']==3 and r['baseline']['stats']['wrong_severe']),None)
    if challenge:
        for name,m in models.items():
            dest=args.out.with_name(args.out.stem+'_'+name+'.png')
            render(m,independent_scene(challenge['seed']),challenge['seed'],dest)
    save(args.out,dict(root=root,cases=rows,challenge=challenge['seed'] if challenge else None))
    for key in models:
        stats=sum((Counter(r[key]['stats']) for r in rows),Counter())
        events=[e for r in rows for e in r[key]['events']]
        print(key,'mixed/severe',stats['mixed'],stats['wrong_severe'],'duplicate',sum(e['duplicate_assigned'] for e in events),'distinct other view',sum(any(v['separation_sigma']>3 for v in e['other_observed']) for e in events),flush=True)
