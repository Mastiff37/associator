"""Measure whether contaminated initial groups yield usable whole-car RTS paths."""
import argparse,json,secrets
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from scored_iteration import roll
from threeway_scene import scene
from audit_scored_iteration import model_from,match_for_reports
from train_directional import PARENT
from tracklet_rms import evaluate_paths,oracle_paths
from audit_directional import pool
from iteration_paths import broken_cars
from sensor_audit import rates,save
from sensor_scene import draw


def stage(d,p,e,oracle):
    src=d[4];info=d[-1];mapping=match_for_reports(p,src)
    attributed=np.array([mapping.get(g,-1) for g in p]);counts=Counter()
    for event in info['changes']:
        i=event['index'];kind=event['kind'];counts[kind]+=1
        if kind=='plant':
            typ=event['clutter_kind'];counts[typ+'_planted']+=1
            counts[typ+'_retained']+=int(p[i]>=0)
        else:counts[kind+'_recovered']+=int(attributed[i]==src[i])
    counts.update(true=len(src[src>=0]),total_changes=len(info['changes']),wrong_car=int(((p>=0)&(src>=0)&(attributed!=src)).sum()),clutter_admitted=int(((p>=0)&(src<0)).sum()))
    paths=evaluate_paths(d,p,oracle)
    return dict(paths=paths,broken=sorted(broken_cars({'paths':paths})),errors=counts,scores=e.totals(p))


def summarize(rows,arm):
    stages=[]
    for ss in zip(*(r[arm] for r in rows)):
        stat=pool(ss);scores=Counter();errors=Counter()
        for v in ss:scores.update(v['scores']);errors.update(v['errors'])
        stat.update(scores=scores,errors=errors,flagged=sum(len(s['broken']) for s in ss),flagged_scenes=sum(bool(s['broken']) for s in ss))
        stages.append(stat)
    return stages


@torch.inference_mode()
def evaluate(out,fraction,count,check=None):
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=True)
    proto=out/'protocol.json';expected=dict(fraction=fraction,count=count,checkpoint=str(check) if check else None)
    if not proto.exists():save(proto,dict(root=secrets.randbits(30),**expected))
    spec=json.loads(proto.read_text());assert all(spec[k]==v for k,v in expected.items())
    models={'frozen':model_from(PARENT)[0]}
    if check:
        models['trained'],ck=model_from(check);assert ck['phase']=='complete'
        if ck['fraction']>.10:
            models['last10']=model_from(Path(__file__).parent/'threeway10_run/resume.pt')[0]
    rows=[]
    for seed in draw(spec['root'],7,0,count):
        path=out/f'scene_{seed}.json'
        if path.exists():
            rows.append(json.loads(path.read_text()));continue
        d=scene(seed,fraction);oracle=oracle_paths(d);row=dict(seed=seed,rate=rates(d)[0],changes=d[-1]['changes'])
        for arm,m in models.items():
            ps,es,_=roll(m,d,2);row[arm]=[stage(d,p,e,oracle) for p,e in zip(ps,es)]
            # Remove retained plants alone to measure their direct endpoint path impact.
            scrub=ps[-1].copy()
            planted=[v['index'] for v in row['changes'] if v['kind']=='plant']
            scrub[planted]=-1
            clean=evaluate_paths(d,scrub,oracle)
            row[arm+'_without_plants']=dict(paths=clean,broken=sorted(broken_cars({'paths':clean})))
        rows.append(row);save(path,row)
    totals={}
    for arm in models:
        end=[row[arm][-1] for row in rows];removed=[row[arm+'_without_plants'] for row in rows]
        totals[arm]=dict(stages=summarize(rows,arm),without_plants=pool(removed),
             flagged_cleared_by_removing_plants=sum(len(set(a['broken'])-set(b['broken'])) for a,b in zip(end,removed)))
    totals['sampling']=sum((Counter(r['rate']) for r in rows),Counter())
    save(out/'summary.json',totals)
    for arm in models:
        st=totals[arm]['stages'][-1];print(arm,'RMS',st['rms'],'oracle',st['correct_rms'],'flags',st['flagged'],'errors',st['errors'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--fraction',type=float,required=True);p.add_argument('--count',type=int,default=64);p.add_argument('--checkpoint',type=Path)
    a=p.parse_args();evaluate(a.out,a.fraction,a.count,a.checkpoint)
