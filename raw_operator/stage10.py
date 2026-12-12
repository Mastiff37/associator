"""First gate only: erase 10% of real assignments, run one shared pass."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from easy_consensus import atomic
from kalman import apply
from slot_bridge import SlotPass, matched_loss, rollout, scene
from unknown_iterate import variable_scene

FIRST=547000
MIXED10_DEV=560000
MIXED10_FINAL=561000
REFINE10_DEV=564000
FIELDS=('erased','recovered','kept','lost','mixed','real','clutter_promoted',
        'reports','clean_points','oracle_clean','fragments','pure_fragments')


class FutureSlotPass(SlotPass):
    """Use strict future context as separate candidate evidence in one pass."""
    uses_reverse=True

    def __init__(self):
        super().__init__()
        self.future_track=nn.Sequential(nn.Linear(7,32),nn.GELU(),nn.Linear(32,1))
        self.future_clutter=nn.Sequential(nn.Linear(6,24),nn.GELU(),nn.Linear(24,1))
        for layer in (self.future_track[-1],self.future_clutter[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def forward(self,h,prev,own,fit,strong,*,reverse):
        logits,occ=super().forward(h,prev,own,fit,strong)
        rev,bwd,ready=reverse
        k=self.capacity
        member=(prev[:,None]==torch.arange(k)[None])
        active=member.any(0)[None]
        cand=torch.stack((fit,bwd,strong.to(h.dtype),ready.to(h.dtype),
                          member.to(h.dtype),own[:,None].expand_as(fit),
                          rev[:,None].expand_as(fit)),-1)
        update=self.future_track(cand).squeeze(-1)
        def peak(values):
            a=values.masked_fill(~active,-1e4).amax(1)
            return torch.where(active.any(),a,torch.zeros_like(a))
        data=torch.stack((own,rev,peak(fit),peak(bwd),
                          strong.any(1).to(h.dtype),ready.any(1).to(h.dtype)),-1)
        clutter=self.future_clutter(data)
        return logits+torch.cat((update,clutter),1),occ



class UncertaintySlotPass(FutureSlotPass):
    """Learn to combine independent directional evidence with its precision."""
    uses_uncertainty=True

    def __init__(self):
        super().__init__()
        self.uncertainty_head=nn.Sequential(nn.Linear(9,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.uncertainty_head[-1].weight)
        nn.init.zeros_(self.uncertainty_head[-1].bias)

    def forward(self,h,prev,own,fit,strong,*,reverse,uncertainty):
        logits,occ=super().forward(h,prev,own,fit,strong,reverse=reverse)
        rev,bwd,ready=reverse
        u,v=uncertainty
        member=prev[:,None]==torch.arange(self.capacity,device=prev.device)[None]
        active=member.any(0)
        pair=torch.stack((fit,bwd,u/5.,v/5.,strong.to(h.dtype),ready.to(h.dtype),
                          member.to(h.dtype),own[:,None].expand_as(fit),
                          rev[:,None].expand_as(fit)),-1)
        delta=self.uncertainty_head(pair).squeeze(-1)*active.to(h.dtype)
        return torch.cat((logits[:,:self.capacity]+delta,logits[:,self.capacity:]),1),occ

def stage_case(seed,clean=False,*,fraction=.10,wrong_tracks=False):
    b,x,h,y=scene(seed,'clean')
    ids=np.flatnonzero(y.numpy()!=12)
    if ids.size and not clean:
        rng=np.random.default_rng(seed+88021)
        if fraction==.10 and not wrong_tracks:
            pool=ids
        else:
            # Keep at least one existing observation on every true track
            # when constructing curriculum examples. No such rule in ML.
            y_np=y.numpy()
            preserve=[rng.choice(np.flatnonzero(y_np==j)) for j in np.unique(y_np[ids])]
            pool=np.setdiff1d(ids,preserve)
        selected=rng.choice(pool,round(fraction*len(ids)),replace=False)
        h[selected]=12
        if wrong_tracks:
            live=np.unique(y.numpy()[ids])
            if len(live)>1:
                for i in selected[:len(selected)//2]:
                    h[i]=int(rng.choice(live[live!=int(y[i])]))
    return b,x,h,y


def attribution(labels,truth,k,*,pred_clutter=None):
    mapped=np.full(len(labels),-1,dtype=int)
    covered={};pure={}
    clutter = k if pred_clutter is None else pred_clutter
    for lab in np.unique(labels[labels!=clutter]):
        idx=labels==lab
        real=truth[idx&(truth<k)]
        if not len(real):continue
        v,c=np.unique(real,return_counts=True)
        if (c==c.max()).sum()!=1:continue
        g=v[c.argmax()];mapped[idx]=g
        covered[g]=covered.get(g,0)+1
        if len(real)==idx.sum() and len(v)==1:pure[g]=pure.get(g,0)+1
    return mapped,sum(max(n-1,0) for n in covered.values()),sum(max(n-1,0) for n in pure.values())


@torch.inference_mode()
def evaluate(model,start=FIRST,count=96,*,fraction=.10,passes=1,wrong_tracks=False,simulation=None,observe=None,seeds=None):
    model.eval()
    fields=FIELDS+(("unassigned_input","unassigned_corrected","wrong_track_input","wrong_track_corrected") if wrong_tracks else ())
    tab=np.zeros((2,4,len(fields)),dtype=int)
    for seed in (range(start,start+count) if seeds is None else seeds):
        n=seed%4
        if simulation is None: _,physical,path=variable_scene(seed,n)
        for case_idx in (0,1):
            if simulation is None:
                b,raw,h,truth=stage_case(seed,clean=bool(case_idx),fraction=fraction,wrong_tracks=wrong_tracks)
            else:
                b,raw,h,truth,physical,truth_pos,noise,motion=simulation(seed, bool(case_idx), wrong_tracks)
            if hasattr(model,'predict_partition'):
                if passes!=1:raise ValueError('Whole-set model supports one pass in this evaluator')
                p=model.predict_partition(raw,h)
                clutter_label=-1
            else:
                _,p=rollout(model,b,raw,h,passes=passes)
                clutter_label=12
            y=truth.numpy();labels=p.numpy();current=h.numpy()
            predicted_track=labels!=clutter_label
            real=y<12; corrupt=real&(current!=y); known=real&~corrupt
            m,frag,pure=attribution(labels,y,12,pred_clutter=clutter_label)
            correct=(m==y)&real
            t=np.array([r.time for r in b])
            if simulation is None: truth_pos=path(t)[np.arange(len(t)),physical.clip(0)] if n else np.zeros((len(t),2))
            if simulation is None: noise=[np.array([.004])]*len(b)
            def clean_points(ids,good,clutter):
                x,ready,jump=apply(b,noise,np.where(ids==clutter,-1,ids),motion=None if simulation is None else motion)
                d=np.linalg.norm(x[:,:2]-truth_pos,axis=1)
                if observe is not None and case_idx==0 and ids is labels:
                    observe(seed, d, ready&real, (real&predicted_track&~correct), known, correct)
                return np.count_nonzero(good&ready&(d<.05)&(jump<.05))
            tab[case_idx,n,:len(FIELDS)]+=[corrupt.sum(),(corrupt&correct).sum(),known.sum(),(known&~correct).sum(),
                (real&predicted_track&~correct).sum(),real.sum(),(predicted_track&~real).sum(),len(b),
                clean_points(labels,correct,clutter_label),clean_points(y,real,12),frag,pure]
            if wrong_tracks:
                unassigned=corrupt&(current==12);wrong=corrupt&(current<12)
                tab[case_idx,n,len(FIELDS):]+=[unassigned.sum(),(unassigned&correct).sum(),
                                                wrong.sum(),(wrong&correct).sum()]
    tables=[{str(n):dict(zip(fields,map(int,row))) for n,row in enumerate(t)} for t in tab]
    if wrong_tracks:
        for table in tables:
            for row in table.values():row['corrupted']=row.pop('erased')
        mode='mixed_corruption'
    else:
        mode='ten_percent' if fraction==.10 else 'twenty_percent'
    return dict(zip((mode,'clean'),tables))


def qualified(v):
    for mode,groups in v.items():
        for n,x in groups.items():
            if n=='0':
                if x['clutter_promoted']:return False
                continue
            if mode!='clean' and x['recovered'] < .90*x.get('corrupted',x.get('erased',0)): return False
            if mode=='mixed_corruption':
                for kind in ('unassigned','wrong_track'):
                    if x[kind+'_corrected'] < .90*x[kind+'_input']: return False
            if x['lost']+x['clutter_promoted'] > .01*x['reports']: return False
            if x['mixed'] > .005*x['real']: return False
            if x['clean_points'] < .90*x['oracle_clean']: return False
    return True


def score(v):
    def gap(x):
        return ((x.get('corrupted',x.get('erased',0))-x['recovered'])+x['lost']+2*x['clutter_promoted']
                +x['mixed']+.5*max(x['oracle_clean']-x['clean_points'],0))
    return sum(gap(x) for groups in v.values() for x in groups.values())


def hard_unassigned_loss(logits, previous, truth, k):
    """Learn from the hardest clutter and erased real examples on each pass."""
    odds=torch.logsumexp(logits[:,:k],dim=1)-logits[:,k]
    pieces=[]
    for real,sign in ((False,-1.),(True,1.)):
        # Include already-promoted clutter to train the second pass to undo it.
        mask=(truth!=k)==real
        if real: mask=mask & (previous==k)
        x=odds[mask]
        if x.numel():
            bad=torch.nn.functional.softplus(-sign*x)
            pieces.append(bad.topk(min(2,bad.numel())).values.mean())
    return torch.stack(pieces).mean() if pieces else logits.sum()*0.


def run(out,warm,limit=16000,*,future=False,stream=716000,stage=10,hard=False,wrong_tracks=False,identity_focus=False,robust_fit=False,refine=False,direction_uncertainty=False):
    if direction_uncertainty and (not refine or hard): raise ValueError("Uncertainty experiment requires the robust refinement without hard loss")
    if refine and not robust_fit: raise ValueError("Refinement requires the 10% robust scoring setup")
    if robust_fit and (stage!=10 or not wrong_tracks or not future):
        raise ValueError('Robust evidence experiment requires the future 10% mixed branch')
    if identity_focus and (stage!=20 or not wrong_tracks or hard): raise ValueError('Identity focus needs mixed corruption and no clutter auxiliary')
    if hard and stage!=20 and not refine: raise ValueError('Hard example training is only for the 20% rung')
    torch.set_num_threads(2);torch.manual_seed(28944)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ck=out/'resume.pt'
        m=UncertaintySlotPass() if direction_uncertainty else FutureSlotPass() if future else SlotPass()
        if robust_fit: m.fit_contamination=.05
        opt=torch.optim.AdamW(m.parameters(),lr=.0004)
        first=0;active=0.;hits=0;stale=0;best=float('inf')
        if ck.exists():
            c=torch.load(ck,weights_only=True)
            if c['phase']!='training':return
            if c.get('future',False)!=future or c.get('stream',716000)!=stream or c.get('stage',10)!=stage or c.get('hard',False)!=hard or c.get('wrong_tracks',False)!=wrong_tracks or c.get('identity_focus',False)!=identity_focus or c.get('robust_fit',False)!=robust_fit or c.get('refine',False)!=refine or c.get('direction_uncertainty',False)!=direction_uncertainty:raise ValueError('Checkpoint parameters differ')
            first=c['step'];active=c['active'];hits=c['hits'];stale=c['stale'];best=c['best']
            m.load_state_dict(c['model']);opt.load_state_dict(c['opt'])
        else:
            parent=torch.load(warm,weights_only=True)
            if refine:
                if parent.get('stage')!=10 or not parent.get('robust_fit') or not parent.get('wrong_tracks') or parent.get('phase')!='validation_gate':
                    raise ValueError('Refinement starts from the frozen validation-qualified robust 10% checkpoint')
            elif stage==20 or wrong_tracks:
                report=json.loads((warm.parent/'independent_paths.json').read_text())
                if parent.get('stage',10)!=10 or parent.get('phase')!='validation_gate' or not report.get('gate') or report.get('step')!=parent.get('step'):
                    raise ValueError('This rung requires the independently qualified unassignment-only checkpoint')
            missing,extra=m.load_state_dict(parent['model'],strict=not future)
            if extra or any(not k.startswith(('future_','uncertainty_head.')) for k in missing):raise ValueError('Incompatible warm start')
        baseline=time.monotonic()
        for step in range(first+1,limit+1):
            m.train()
            if stage==10 and not wrong_tracks:
                clean=step%5==0;fraction=.10;passes=1;mixed_case=False
            elif stage==10:
                residue=(step-1)%20
                clean=residue<3
                mixed_case=residue>=7
                fraction=.10;passes=1
            else:
                # 65% current rung, 20% approved previous rung, 15% clean.
                residue=(step-1)%20
                clean=residue<3
                replay=3<=residue<7
                fraction=.10 if replay else .20
                passes=1 if replay else 2
                mixed_case=wrong_tracks and not replay
            b,x,h,y=stage_case(stream+step,clean=clean,fraction=fraction,wrong_tracks=mixed_case)
            assignments=[] if hard else None
            vals,_=rollout(m,b,x,h,passes=passes,assignments=assignments)
            losses=[matched_loss(*v,y,m.capacity,
                        identity_weight=.5 if identity_focus and j==0 and passes==2 else 0.)
                    for j,v in enumerate(vals)]
            if hard:
                losses=[loss+.10*hard_unassigned_loss(v[0],prev,y,m.capacity)
                        for loss,v,prev in zip(losses,vals,assignments)]
            loss=losses[0] if passes==1 else .42*losses[0]+.58*losses[1]
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
            if step%400 and step!=limit:continue
            elapsed=active+time.monotonic()-baseline
            if stage==10 and not wrong_tracks:
                v=evaluate(m)
                replay_val=None
            elif stage==10:
                v=evaluate(m,start=REFINE10_DEV if refine else MIXED10_DEV,fraction=.10,passes=1,wrong_tracks=True)
                replay_val=evaluate(m,start=REFINE10_DEV if refine else MIXED10_DEV,fraction=.10,passes=1)
            else:
                v=evaluate(m,start=555000 if wrong_tracks else 551000,fraction=.20,passes=2,wrong_tracks=wrong_tracks)
                replay_val=evaluate(m,start=555000 if wrong_tracks else 551000,fraction=.10,passes=1)
            good=qualified(v) and (replay_val is None or qualified(replay_val))
            hits=hits+1 if good else 0
            val=score(v)+(0 if replay_val is None else score(replay_val))
            better=val<best-1
            if better:best=val;stale=0
            else:stale+=1
            if stale in (5,9):
                for group in opt.param_groups:group['lr']*=.5
            phase=('validation_gate' if hits>=3 and step>=2000 else
                   'plateau' if stale>=13 or step==limit else 'training')
            c=dict(step=step,active=elapsed,hits=hits,stale=stale,best=best,phase=phase,future=future,stream=stream,stage=stage,hard=hard,wrong_tracks=wrong_tracks,identity_focus=identity_focus,robust_fit=robust_fit,refine=refine,direction_uncertainty=direction_uncertainty,
                   model=m.state_dict(),opt=opt.state_dict())
            if better:atomic(c,out/'best.pt')
            atomic(c,ck)
            print(json.dumps(dict(step=step,active=elapsed,passes=1 if stage==10 else 2,corruption=stage/100,wrong_tracks=wrong_tracks,
                                  hits=hits,stale=stale,phase=phase,validation=v,replay_validation=replay_val)),flush=True)
            if phase!='training':return


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path(__file__).parent/'stage10_run')
    p.add_argument('--warm',type=Path,default=Path(__file__).parent/'slot_bridge_peer_control_run'/'resume.pt')
    p.add_argument('--future',action='store_true')
    p.add_argument('--stream',type=int,default=716000)
    p.add_argument('--stage',type=int,choices=(10,20),default=10)
    p.add_argument('--hard',action='store_true')
    p.add_argument('--wrong-tracks',action='store_true')
    p.add_argument('--identity-focus',action='store_true')
    p.add_argument('--robust-fit',action='store_true')
    p.add_argument('--refine',action='store_true')
    p.add_argument('--direction-uncertainty',action='store_true')
    a=p.parse_args();run(a.out,a.warm,future=a.future,stream=a.stream,stage=a.stage,hard=a.hard,wrong_tracks=a.wrong_tracks,identity_focus=a.identity_focus,robust_fit=a.robust_fit,refine=a.refine,direction_uncertainty=a.direction_uncertainty)
