"""Sparse repair with a fresh signed score per observation, at every pass."""
import argparse
import fcntl
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from easy_consensus import atomic
from fit_evidence import assignment_scores
from repair_curriculum import SparseRepair, case, counts, meets_quality_gate, VAL, TEST, DIR, status


def normalized(x):
    return torch.from_numpy(np.sign(x)*np.log1p(np.abs(x))/5.).float()


def loop(model,b,raw,h,k,passes=2,*,final_scores=False,predictions=None):
    """Learn from hard partitions actually emitted, not resampled noise."""
    noise=[np.full(len(r.z),.004) for r in b]
    ret=[]
    for i in range(passes):
        current,fit,strength=assignment_scores(b,noise,h.cpu().numpy(),k)
        kwargs={}
        if getattr(model,'uses_shadow',False):
            from fit_shadow import one_omission
            kwargs['shadow']=normalized(one_omission(b,noise,h.cpu().numpy(),k))
        if getattr(model,'uses_reverse',False):
            from fit_evidence import reverse_assignment_scores
            own, backward, strong = reverse_assignment_scores(b,noise,h.cpu().numpy(),k)
            kwargs['reverse']=(normalized(backward),torch.as_tensor(strong),normalized(own))
        if predictions is not None:
            kwargs['return_prediction']=True
        result=model(*raw,h,normalized(fit),torch.as_tensor(strength),k,normalized(current),**kwargs)
        p,e=result[:2]
        if predictions is not None:
            predictions.append(result[2])
        ret.append((p,e,h,current))
        h=p.detach().argmax(1)
    if final_scores:
        return ret,h,assignment_scores(b,noise,h.cpu().numpy(),k)[0]
    return ret,h


@torch.no_grad()
def check(m,bank):
    totals=np.zeros(5,dtype=int)
    first=totals.copy()
    by_count={n:totals.copy() for n in range(4)}
    m.eval()
    for b,raw,h,y,k,n in bank:
        a,z=loop(m,b,raw,h,k)
        first+=counts(a[0][0].argmax(1),h,y)
        c=counts(z,h,y)
        totals+=c;by_count[n]+=c
    wrong,fixed,new,clean,on_clean=map(int,totals)
    return dict(injected=wrong,fixed=fixed,new=new,correct_inputs=clean,new_on_clean_scenes=on_clean,
                remaining=wrong-fixed+new,first_pass=first.tolist(),
                by_count={n:s.tolist() for n,s in by_count.items()})


def warm(m):
    p=torch.load(DIR/'repair_sparse_run/best.pt',weights_only=True)['model']
    target=m.state_dict()
    for k,w in p.items():
        if w.shape!=target[k].shape:
            target[k].zero_()
            target[k][:,:w.shape[1]]=w
        else:
            target[k]=w
    m.load_state_dict(target)


def run(out,history=False,cascade=False,shadow=False,shadow_control=False,preserve=False,reverse=False):
    torch.set_num_threads(2)
    lock=(out/'run.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Trainer already active.')
    torch.manual_seed(6283)
    if reverse:
        from fit_history import ReverseEvidenceRepair
        m=ReverseEvidenceRepair()
        start=torch.load(DIR/'repair_preserve_run/resume.pt',weights_only=True)
        missing,extra=m.load_state_dict(start['model'],strict=False)
        assert missing and all(name.startswith('reverse_') for name in missing) and not extra
    elif shadow:
        from fit_history import ShadowRepair
        m=ShadowRepair()
        start=torch.load(DIR/('repair_shadow_run/resume.pt' if preserve else 'repair_history_run/best.pt'),weights_only=True)
        missing,extra=m.load_state_dict(start['model'],strict=False)
        assert (not missing if preserve else (missing and all(name.startswith('shadow_') for name in missing))) and not extra
    elif history:
        from fit_history import HistoryRepair
        m=HistoryRepair()
        baseline='repair_history_run' if cascade else 'repair_rescored_run'
        start=torch.load(DIR/baseline/'best.pt',weights_only=True)
        missing,extra=m.load_state_dict(start['model'],strict=cascade)
        assert not extra and all(name.startswith('history_') for name in missing)
    else:
        m=SparseRepair(with_current_score=True);warm(m)
    opt=torch.optim.AdamW(m.parameters(),lr=.0004)
    first=0; best=float('inf'); stale=0; hits=0; elapsed=0.; terminal=None
    last=out/'resume.pt'
    if last.exists():
        c=torch.load(last,weights_only=True)
        assert bool(c.get('history_context',False))==history and bool(c.get('cascade_training',False))==cascade and bool(c.get('shadow_context',False))==shadow and bool(c.get('shadow_control',False))==shadow_control and bool(c.get('preserve_training',False))==preserve and bool(c.get('reverse_evidence',False))==reverse, 'Choose a separate run directory for this study.'
        m.load_state_dict(c['model']);opt.load_state_dict(c['optimizer'])
        first=c['step'];best=c['best'];stale=c['stale'];hits=c['hits'];elapsed=c['active_seconds']
        terminal=c.get('terminal')
    test_seeds=range(517000,517096) if reverse else range(512000,512096) if preserve else TEST
    if terminal:
        status(out,phase=terminal,step=first,active_seconds=elapsed)
        if terminal=='sparse_validation_passed' and not (out/'test.json').exists():
            (out/'test.json').write_text(json.dumps(check(m,[(*case(s,raw=True),s%4) for s in test_seeds]),indent=2))
        return
    t0=time.monotonic()
    active=lambda:elapsed+time.monotonic()-t0
    status(out,phase='building_validation',step=first,active_seconds=active())
    bank=[(*case(s,raw=True),s%4) for s in VAL]
    for i in range(first+1,10**8):
        m.train()
        regime=None
        if cascade:
            if i%10<3:regime='cascade'
            elif i%10==3:regime='clean'
        seed=(641000 if reverse else 601000 if preserve else (591000 if (shadow or shadow_control) else (581000 if cascade else (571000 if history else 541000))))+i
        b,raw,h,y,k=case(seed,raw=True,regime=regime)
        a,_=loop(m,b,raw,h,k)
        loss=0
        for j,(p,e,previous,_) in enumerate(a):
            # The current rung still contains only sparse seeded corruption.
            # The next pass is trained on actual edits, including bad edits.
            point=F.cross_entropy(p,y,reduction='none')
            real=y<k
            row=real[:,None]&real[None]
            pair=F.binary_cross_entropy_with_logits(e[row],(y[:,None]==y[None])[row].float()) if row.any() else p.new_zeros(())
            penalty=p.new_zeros(())
            if preserve:
                clean=previous==y
                # Training-only guard against competing edits on correct
                # inputs. Wrong labels still learn through the ordinary loss.
                alternatives=p.masked_fill(F.one_hot(previous,k+1).bool(),-1e4)
                keep=p.gather(1,previous[:,None]).squeeze(1)
                excess=F.relu(.4+alternatives.amax(1)-keep)
                penalty=(excess*clean).mean()
            loss+=(.42 if j==0 else .58)*((torch.where(previous==y,1.,3.)*point).mean()+.35*pair+.5*penalty)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
        if i%20==0:status(out,phase='training_sparse',step=i,active_seconds=active())
        if i%400==0:
            v=check(m,bank);q=v['remaining']
            hits=hits+1 if meets_quality_gate(v) else 0
            if q<best:best=q;stale=0;atomic(dict(model=m.state_dict(),step=i,history_context=history,cascade_training=cascade,shadow_context=shadow,shadow_control=shadow_control,preserve_training=preserve,reverse_evidence=reverse),out/'best.pt')
            else:stale+=1
            if stale in (4,8):
                for group in opt.param_groups:group['lr']*=.5
            if i>=6000 and hits>=3:terminal='sparse_validation_passed'
            if i>=6000 and stale>=12 and not terminal:terminal='sparse_plateau_needs_fix'
            atomic(dict(model=m.state_dict(),optimizer=opt.state_dict(),step=i,best=best,stale=stale,
                        hits=hits,active_seconds=active(),terminal=terminal,history_context=history,cascade_training=cascade,shadow_context=shadow,shadow_control=shadow_control,preserve_training=preserve,reverse_evidence=reverse),last)
            print(json.dumps(dict(step=i,validation=v,consecutive_passes=hits,stale=stale,
                                  active_seconds=active())),flush=True)
            status(out,phase=terminal or 'training_sparse',step=i,active_seconds=active(),
                   consecutive_passes=hits,stale=stale)
            if terminal:
                if terminal=='sparse_validation_passed':
                    t=check(m,[(*case(s,raw=True),s%4) for s in test_seeds])
                    (out/'test.json').write_text(json.dumps(t,indent=2))
                    print('independent sparse check',t,flush=True)
                break


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=DIR/'repair_rescored_run')
    p.add_argument('--history-context',action='store_true')
    p.add_argument('--cascade-training',action='store_true')
    p.add_argument('--shadow-context',action='store_true')
    p.add_argument('--matched-shadow-control',action='store_true')
    p.add_argument('--preserve-training',action='store_true')
    a=p.parse_args()
    if a.preserve_training:
        a.shadow_context=True
    if a.shadow_context and a.matched_shadow_control:
        p.error('Shadow evidence and control modes are mutually exclusive.')
    if a.shadow_context or a.matched_shadow_control:
        a.cascade_training=True
    if a.cascade_training:
        a.history_context=True
    if a.history_context and a.out==DIR/'repair_rescored_run':
        a.out=DIR/('repair_preserve_run' if a.preserve_training else
                   'repair_shadow_run' if a.shadow_context else
                   'repair_shadow_control' if a.matched_shadow_control else
                   'repair_cascade_run' if a.cascade_training else 'repair_history_run')
    a.out.mkdir(parents=True,exist_ok=True)
    run(a.out,a.history_context,a.cascade_training,a.shadow_context,a.matched_shadow_control,a.preserve_training)
