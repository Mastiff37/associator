"""Fresh paired verification of second-pass repairs on identical model-generated groups."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import secrets
import numpy as np
import torch
from audit_scored_iteration import model_from, match_for_reports, FixedPartition
from audit_maneuver import angles
from independent_plots import render, COLORS
from iteration_paths import broken_cars
from scored_iteration import score, scene, roll
from sensor_scene import draw
from sensor_audit import save, rates
from tracklet_rms import evaluate_paths, oracle_paths
from train_directional import PARENT, common_start, totals
from audit_rts import grid_states
from maneuver import GRID, MOTION


def describe(d,p,oracle):
    paths=evaluate_paths(d,p,oracle)
    return dict(paths=paths,broken=sorted(broken_cars({'paths':paths})))


def boundary_breaks(stage):
    return [t for t in stage['paths']['tracklets']
            if t.get('identity_window',0)>.045 and t['window_path_error']>2.5*t['window_oracle_error']
            and t['identity_rms']>1.5*t['identity_oracle_rms'] and (t['identity_time']<=5 or t['identity_time']>=45)]


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def evaluate(seed,models,parent,start=None):
    d=scene(seed);oracle=oracle_paths(d)
    p,mem=common_start(parent,d) if start is None else start
    shared=describe(d,p,oracle)
    row=dict(seed=seed,shared=shared,partition_hash=digest(p),memory_hash=digest(mem.numpy()),
             sampling=rates(d)[0],reports=len(p))
    for name,m in models.items():
        h,e,_=roll(m,d,1,start=p,memory=mem)
        assert digest(h[0])==row['partition_hash'] and digest(mem.numpy())==row['memory_hash']
        own,oe,_=roll(m,d,2)
        row[name]=dict(common_end=describe(d,h[-1],oracle),common_scores=totals(h,e),
                       own=[describe(d,lab,oracle) for lab in own[1:]],own_scores=totals(own,oe))
        if seed==1746829569103587655803:
            mapped=match_for_reports(h[-1],d[4])
            row[name]['sanity_reports']=[dict(i=i,truth=int(d[4][i]),start=int(p[i]),
                end=int(h[-1][i]),end_car=mapped.get(int(h[-1][i]),-1),
                future_llr=e[0].future.llr[i].tolist(),future_support=e[0].future.supported[i].tolist(),
                forward_support=e[0].supported[i].tolist()) for i in [67,125]]
    assert row['future']['common_scores'][0]==row['forward']['common_scores'][0]
    return row


def pool(stages):
    counts=Counter();sse=ref=0.;n=0
    for st in stages:
        paths=st['paths']
        counts.update({k:v for k,v in paths.items() if k!='tracklets'})
        for t in paths['tracklets']:
            if t.get('common'):
                n+=t['common'];sse+=t['rms']**2*t['common'];ref+=t['oracle_rms']**2*t['common']
    return dict(counts=counts,rms=float(np.sqrt(sse/n)),correct_rms=float(np.sqrt(ref/n)))


def transitions(starts,ends):
    c=Counter()
    for a,b in zip(starts,ends):
        x=set(a['broken']);y=set(b['broken'])
        c.update(dict(repaired=len(x-y),persistent=len(x&y),new=len(y-x),
                      intact_both=a['paths']['truth_count']-len(x|y)))
    return c


def summarize(rows):
    shared=[r['shared'] for r in rows]
    result=dict(scenes=len(rows),shared=pool(shared),sampling=sum((Counter(r['sampling']) for r in rows),Counter()))
    for arm in ('future','forward'):
        end=[r[arm]['common_end'] for r in rows];one,two=zip(*(r[arm]['own'] for r in rows))
        result[arm]=dict(common=pool(end),change=transitions(shared,end),own_one=pool(one),own_two=pool(two),
                         own_change=transitions(one,two))
        for key in ('own_scores','common_scores'):
            table=[]
            for stage in zip(*(r[arm][key] for r in rows)):
                totals={}
                for direction in ('forward','future'):
                    counts=Counter()
                    for v in stage:counts.update(v[direction])
                    totals[direction]=counts
                table.append(totals)
            result[arm][key]=table
    return result


def plot_case(row,models,parent,out,focus=None):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    seed=row['seed'];d=scene(seed);p,mem=common_start(parent,d)
    b,_,_,_,src,truth,noise,_=d
    forward=roll(models['forward'],d,1,start=p,memory=mem)[0][-1]
    future=roll(models['future'],d,1,start=p,memory=mem)[0][-1]
    tracks=boundary_breaks(row['shared'])
    if focus is not None:
        car,when=focus
        tracks=[dict(t,identity_time=when) for t in row['shared']['paths']['tracklets'] if t.get('majority')==car]
    if not tracks:return
    def priority(t):
        car=t['majority']
        return (car in row['forward']['common_end']['broken'] and car not in row['future']['common_end']['broken'],t['identity_window'])
    tr=max(tracks,key=priority);car=tr['majority'];when=tr['identity_time']
    est=[grid_states(b,noise,h,GRID,MOTION) for h in (src,p,forward,future)]
    groups=[car,tr['group']]
    for pred in [forward,future]:
        mapping=match_for_reports(pred,src)
        choices=[g for g,c in mapping.items() if c==car]
        groups.append(max(choices,key=lambda g:int(((p==tr['group'])&(pred==g)).sum())) if choices else None)
    fig,axes=plt.subplots(2,4,figsize=(16,8.4))
    sample=np.abs(GRID-when)<=3;tick=np.argmin(abs(GRID-when));points=[truth[sample,car,:2]]
    full=[truth[:,:,:2].reshape(-1,2)]
    for j,(name,paths,g) in enumerate(zip(['Correct memberships','Shared pass one','Forward-only pass two','Forward + future pass two'],est,groups)):
        a,z=axes[:,j]
        for c in range(truth.shape[1]):a.plot(*truth[:,c,:2].T,'--',c=COLORS[c],lw=3)
        for _,sm in paths.values():a.plot(*sm.T,c='#222222',lw=1.4);full.append(sm)
        z.plot(*truth[sample,car,:2].T,'--',lw=3,c=COLORS[car]);z.scatter(*truth[tick,car,:2],s=55,facecolor='white',edgecolor=COLORS[car],zorder=3)
        if g in paths:
            sm=paths[g][1];z.plot(*sm[sample].T,c='black',lw=1.8);points.append(sm[sample])
            if np.isfinite(sm[tick]).all():z.scatter(*sm[tick],c='black',s=35);z.plot(*np.stack([truth[tick,car,:2],sm[tick]]).T,':',color='#a02a6d')
        a.set_title(name,fontsize=14,weight='bold')
    for axs,pts in zip(axes,[full,points]):
        xy=np.concatenate(pts);xy=xy[np.isfinite(xy).all(1)];lo=xy.min(0);hi=xy.max(0);pad=np.maximum(.12*(hi-lo),.009)
        for a in axs:a.set(xlim=(lo[0]-pad[0],hi[0]+pad[0]),ylim=(lo[1]-pad[1],hi[1]+pad[1]),aspect='equal',xlabel='x position');a.grid(alpha=.15)
    axes[0,0].set_ylabel('All cars · y position');axes[1,0].set_ylabel(f'Car {car+1} detail · y position')
    fig.suptitle(f'Car {car+1} at {when:g} s · same reports and first-pass groups',fontsize=20,weight='bold')
    fig.legend(handles=[Line2D([],[],ls='--',c=COLORS[c],lw=3,label=f'Car {c+1} truth') for c in range(truth.shape[1])]+[Line2D([],[],c='black',label='RTS estimate')],loc='upper center',bbox_to_anchor=(.5,.93),ncol=4,frameon=False)
    fig.text(.5,.025,'At the marked time, the open circle is truth and the black dot is the estimated position.',ha='center')
    fig.tight_layout(rect=(0,.05,1,.87));fig.savefig(out/'common_path.png',dpi=150,bbox_inches='tight');plt.close(fig)
    render(FixedPartition(future),d,seed,out/'future_endpoint.png')
    diag=render(FixedPartition(forward),d,seed,out/'forward_endpoint.png')
    save(out/'plot_case.json',dict(seed=seed,car=car,time=when,shared=tr,forward_wrong=len(diag['events'])))


@torch.inference_mode()
def audit(run,out):
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    protocol=out/'protocol.json'
    if not protocol.exists():save(protocol,dict(root=secrets.randbits(30)))
    root=json.loads(protocol.read_text())['root']
    models={}
    for arm in ('forward','future'):
        m,c=model_from(run/(arm+'.pt'));assert c['phase']=='complete' and c['use_future']==(arm=='future')
        models[arm]=m
    parent,_=model_from(PARENT)
    def fetch(seed):
        path=out/f'scene_{seed}.json'
        if not path.exists():save(path,evaluate(seed,models,parent))
        return json.loads(path.read_text())
    ordinary=[fetch(seed) for seed in draw(root,7,0,96)]
    save(out/'ordinary.json',summarize(ordinary))
    print('Ordinary paired draw complete',flush=True)
    target=[];examined=0
    for block in range(16):
        if len(target)>=12 or examined>=1024:break
        for seed in draw(root,8,block,4096):
            if seed%4!=3:continue
            d=scene(seed)
            if len(d[7]['operators'])!=2:continue
            if not any(np.any(valid & (abs(a)>=np.pi/4)) for a,valid in (angles(v[:,:2]) for v in d[5].transpose(1,0,2))):continue
            examined+=1
            p,mem=common_start(parent,d)
            stage=describe(d,p,oracle_paths(d))
            if boundary_breaks(stage):
                row=fetch(seed)
                assert row['partition_hash']==digest(p)
                target.append(row)
                print('Boundary paths',len(target),'from',examined,flush=True)
            if len(target)>=12 or examined>=1024:break
    save(out/'boundary.json',dict(examined=examined,seeds=[r['seed'] for r in target],summary=summarize(target) if target else None))
    sanity=fetch(1746829569103587655803)
    if target:
        chosen=next((r for r in target if set(r['shared']['broken']) & set(r['forward']['common_end']['broken']) - set(r['future']['common_end']['broken'])),target[0])
        plot_case(chosen,models,parent,out)
    print('Audit complete',root,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();audit(a.run,a.out)
