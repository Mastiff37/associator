"""Fresh same-start scored/control comparison and diagnosis of actual paths."""
import argparse
from collections import Counter
from pathlib import Path
import secrets
import numpy as np
import torch
from independent_plots import render
from plot_stage10 import load
from audit_rate import counts
from audit_maneuver import angles
from scored_iteration import ScoredPass,roll,scene,score
from sensor_audit import save,rates
from sensor_scene import draw
from tracklet_rms import oracle_paths,evaluate_paths


def model_from(path):
    ck=torch.load(path,weights_only=True);m=ScoredPass(contrast=ck.get('contrast',False),recurrent=ck.get('recurrent',False),directional=ck.get('directional',False),use_future=ck.get('use_future',True),report_presence=ck.get('report_presence',False));m.load_state_dict(ck['model'])
    return m.eval(),ck


class FixedPartition:
    def __init__(self,p):self.p=p
    def predict_partition(self,x,h):return torch.as_tensor(self.p)


def canonical(p):
    out=np.full_like(p,-1)
    for g in np.unique(p[p>=0]):
        ii=np.flatnonzero(p==g);out[ii]=ii[0]
    return out


def match_for_reports(p,src):
    matched={}
    for g in np.unique(p[p>=0]):
        real=src[(p==g)&(src>=0)]
        if len(real):matched[int(g)]=int(np.bincount(real).argmax())
    return matched


def diagnose(data,ps,es,broken):
    b,_,_,_,src,states,noise,inf=data
    p=ps[1];e=es[1];mapped=match_for_reports(p,src)
    labels=sorted(mapped)
    t=np.array([r.time for r in b]);target_time=broken['worst_time']
    # Include foreign admissions and true members that went somewhere else.
    group=broken['group'];car=broken['majority'] if broken['majority']>=0 else broken['car']
    candidates=np.flatnonzero(((p==group)&(src!=car))|((src==car)&(p!=group)))
    candidates=sorted(candidates,key=lambda i:abs(t[i]-target_time))
    clean_score=score(b,noise,src)
    oracle=oracle_paths(data)
    events=[]
    for i in candidates[:16]:
        true_groups=[g for g in labels if mapped[g]==src[i]]
        if src[i]>=0 and not true_groups:continue
        true_g=max(true_groups,key=lambda g:int((p==g).sum())) if true_groups else -1
        comp=p.copy();comp[inf['view']==inf['view'][i]]=-1
        cross=score(b,noise,comp)
        def value(ev,g):
            if g<0:return 0. # unassigned / clutter reference
            ii=np.flatnonzero(ev.ids==g)
            if not len(ii) or not ev.supported[i,ii[0]]:return None
            return float(ev.llr[i,ii[0]])
        corrected=p.copy();corrected[i]=true_g
        modified=evaluate_paths(data,corrected,oracle)
        rows=[r for r in modified['tracklets'] if r['group']==group and 'rms' in r]
        affected=min(rows,key=lambda r:abs(r['start']-broken['start'])) if rows else {}
        events.append(dict(index=int(i),t=float(t[i]),actual_car=int(src[i]),initial=int(ps[0][i]),
            pass1=int(p[i]),pass2=int(ps[2][i]),correct_group=int(true_g),
            pass2_car=match_for_reports(ps[2],src).get(int(ps[2][i]),-1),
            pass1_live_correct=value(e,true_g),pass1_live_incumbent=value(e,p[i]),
            other_views_live_correct=value(cross,true_g),other_views_live_incumbent=value(cross,p[i]),
            oracle_forward_correct=value(clean_score,src[i]),oracle_forward_incumbent=value(clean_score,mapped.get(p[i],-1)),
            counterfactual_tracklet_rms=affected.get('rms'),counterfactual_window_excess=affected.get('worst_window'),
            incumbent_unassigned=bool(p[i]<0),query_source=int(inf['view'][i])))
    return events


def describe(data,p,e,oracle):
    association=counts(data[3],p,data[2],np.ones(len(p),bool))
    result=dict(scores=e.totals(p),paths=evaluate_paths(data,p,oracle),association=association)
    if e.future is not None:result["future_scores"]=e.future.totals(p)
    return result


def case_plots(model,data,seed,out,history=None,stages=(1,2)):
    if history is None:history=roll(model,data,2)[0]
    for stage in stages:
        dest=out if stage==2 else out.with_name(out.stem+'_pass1.png')
        render(FixedPartition(history[stage]),data,seed,dest)


@torch.inference_mode()
def final(out,run_dir,count=96,compare_dir=None):
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    root=secrets.randbits(30);models={}
    for arm in ('scored','control'):
        models[arm],c=model_from(run_dir/(arm+'.pt'))
        if c['phase']!='complete':raise RuntimeError('Training incomplete')
    if compare_dir is not None:
        for arm in ('scored','control'):
            models['parent_'+arm],c=model_from(compare_dir/(arm+'.pt'))
            if c['phase']!='complete':raise RuntimeError('Parent checkpoint incomplete')
    hybrid=load(Path(__file__).parent/'sensor_cross_view_run/resume.pt')[0] if compare_dir is None else None
    seeds=draw(root,7,0,count)
    rows=[];cycle=[];parent_cycle=[]
    for seed in seeds:
        data=scene(seed);oracle=oracle_paths(data);stat,_=rates(data)
        row=dict(seed=seed,n=seed%4,sampling=stat)
        for arm,m in models.items():
            ps,es,_=roll(m,data,2,scored=arm.endswith('scored'))
            if 'initial' not in row:row['initial']=describe(data,ps[0],es[0],oracle)
            row[arm]=[describe(data,p,e,oracle) for p,e in zip(ps[1:],es[1:])]
            probe=parent_cycle if arm=='parent_scored' else cycle
            if arm.endswith('scored') and len(probe)<32:
                pp,ee,_=roll(m,data,6)
                partitions=[canonical(p) for p in pp]
                repeat=[]
                for j in range(1,len(pp)):
                    prior=[i for i in range(j) if np.array_equal(partitions[i],partitions[j])]
                    repeat.append(j-prior[-1] if prior else 0)
                identity=[]
                for partition in pp:
                    mapping=match_for_reports(partition,data[4])
                    identity.append(np.array([mapping.get(int(g),-2 if g>=0 else -1) for g in partition]))
                a,b,c,d,f=identity[2:]
                alternating=(a==c)&(c==f)&(b==d)&(a!=b)
                probe.append(dict(seed=seed,period=repeat,persistent_alternating_reports=int(alternating.sum()),
                    persistent_period_two=bool(repeat[-3:]==[2,2,2]),states=[e.totals(p) for p,e in zip(pp,ee)]))
        if hybrid is not None:
            ph=hybrid.predict_partition(data[1],data[2]).numpy()
            row['frozen_hybrid']=describe(data,ph,score(data[0],data[6],ph),oracle)
        rows.append(row)
    save(out/'confirmation.json',dict(root=root,rows=rows,cycle=cycle,parent_cycle=parent_cycle))
    # A distinct stream for plots, with selection exclusively on truth motion
    # and the first pass. No checkpoint or threshold selection on these draws.
    first=None;strongest=None;inspected=0
    for seed in draw(root,8,0,640):
        if seed%4!=3:continue
        data=scene(seed)
        if not any(np.any(ok&(abs(a)>=np.pi/4)) for a,ok in (angles(s[:,:2]) for s in data[5].transpose(1,0,2))):continue
        oracle=oracle_paths(data);ps,es,_=roll(models['scored'],data,2);inspected+=1
        paths=evaluate_paths(data,ps[1],oracle)
        tr=max(paths['tracklets'],key=lambda v:v.get('identity_window',0),default={})
        if first is None:
            case_plots(models['scored'],data,seed,out/'fresh_turn.png',ps)
            first=dict(seed=seed,stages=[describe(data,p,e,oracle) for p,e in zip(ps,es)])
        if strongest is None or tr.get('identity_window',0)>strongest[0].get('identity_window',0):
            strongest=(tr,seed)
        if tr.get('identity_window',0)>.045 and tr['window_path_error']>2.5*tr['window_oracle_error'] and tr['identity_rms']>1.5*tr['identity_oracle_rms']:
            strongest=(tr,seed)
            break
    if strongest:
        tr,seed=strongest;data=scene(seed);oracle=oracle_paths(data);ps,es,_=roll(models['scored'],data,2)
        case_plots(models['scored'],data,seed,out/'path_case.png',ps)
        if 'identity_time' in tr:tr.update(display_car=tr['majority'],display_time=tr['identity_time'])
        events=diagnose(data,ps,es,dict(tr,worst_time=tr.get('display_time',tr.get('worst_time')))) if 'worst_time' in tr else []
        save(out/'path_case.json',dict(seed=seed,inspected=inspected,selected_tracklet=tr,events=events,
                  stages=[describe(data,p,e,oracle) for p,e in zip(ps,es)]))
    save(out/'fresh_turn.json',first)
    from summarize_iteration import summarize
    summarize(out)
    print('Final paired scenes',count,'plot scenes inspected',inspected,'largest sustained excess',strongest[0].get('worst_window') if strongest else None,flush=True)


@torch.inference_mode()
def plot_entry(path,out):
    m,c=model_from(path);root=secrets.randbits(30)
    for seed in draw(root,10,0,256):
        if seed%4!=3:continue
        data=scene(seed)
        if any(np.any(mask&(abs(a)>=np.pi/4)) for a,mask in (angles(x[:,:2]) for x in data[5].transpose(1,0,2))):break
    out.parent.mkdir(parents=True,exist_ok=True)
    ps,es,_=roll(m,data,2,scored=c['arm']=='scored');case_plots(m,data,seed,out,ps)
    save(out.with_suffix('.json'),dict(root=root,seed=seed,stages=[describe(data,p,e,oracle_paths(data)) for p,e in zip(ps,es)]))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run_dir',type=Path);p.add_argument('out',type=Path);p.add_argument('--count',type=int,default=96)
    p.add_argument('--compare-dir',type=Path)
    a=p.parse_args();final(a.out,a.run_dir,a.count,a.compare_dir)
