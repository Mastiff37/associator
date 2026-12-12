"""Aggregate stored scene receipts without redrawing or selecting a checkpoint."""
import json
from collections import Counter
from pathlib import Path
import argparse
import numpy as np
from sensor_audit import save


def summarize(out):
    receipt=json.loads((out/'confirmation.json').read_text())
    rows=receipt['rows']
    arms={'initial':[r['initial'] for r in rows]}
    if 'frozen_hybrid' in rows[0]:arms['frozen_hybrid']=[r['frozen_hybrid'] for r in rows]
    for key in ('scored','control','parent_scored','parent_control'):
        if key in rows[0]:
            for i in range(2):arms[f'{key}{i+1}']=[r[key][i] for r in rows]
    result={}
    for name,stages in arms.items():
        totals=Counter();sc=Counter();assoc=Counter();tracks=[]
        for stage in stages:
            p=stage['paths']
            totals.update({k:v for k,v in p.items() if k!='tracklets'})
            tracks.extend(r for r in p['tracklets'] if r.get('common',0))
            # Counter.update preserves negative values (Counter addition does not).
            sc.update(stage['scores']);assoc.update(stage['association'])
        weight=sum(t['common'] for t in tracks)
        result[name]=dict(scores=sc,paths=totals,association=assoc,compared_epochs=weight,
            rms=float(np.sqrt(sum(t['common']*t['rms']**2 for t in tracks)/weight)),
            oracle_rms=float(np.sqrt(sum(t['common']*t['oracle_rms']**2 for t in tracks)/weight)),
            mean_tracklet_rms=float(np.mean([t['rms'] for t in tracks])),
            median_tracklet_rms=float(np.median([t['rms'] for t in tracks])),
            sustained_cases=sum(any(t.get('worst_window',0)>.1 and t.get('rms',0)>2*t.get('oracle_rms',1)
                                    for t in s['paths']['tracklets']) for s in stages))
    cycles=receipt['cycle']
    sampling=Counter()
    for r in rows:sampling.update(r['sampling'])
    final=dict(root=receipt['root'],scene_count=len(rows),sampling=sampling,arms=result,
               cycles=dict(cases=len(cycles),persistent_two=sum(r['persistent_period_two'] for r in cycles),
                           alternating_reports=sum(r['persistent_alternating_reports'] for r in cycles),
                           fixed_by_endpoint=sum(r['period'][1]==1 for r in cycles),
                           fixed_by_pass_six=sum(r['period'][-1]==1 for r in cycles)))
    save(out/'summary.json',final)
    return final


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);args=a.parse_args()
    print(json.dumps(summarize(args.out),indent=2))
