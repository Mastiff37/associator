"""Resumable online training with a fixed validation split and early stopping."""
import argparse, fcntl, json, os, time
from pathlib import Path
import numpy as np
import torch
from core import pack,decode
from relation import RelationPartition
from simulator import generate,base
from kalman import apply,reference
from check_holistic import identity_diagnostics
from train_holistic import soft_masked
from masked_operator import MaskedOperator
from run import loss

HERE=Path(__file__).resolve().parent
VAL_SEEDS=(421101,421307)
CHECK_EVERY=120
MIN_STEPS=1200
PATIENCE=9
DELTA=.002
OFFSET=-.75

def atom(path,data,checkpoint=False):
    tmp=path.with_suffix(path.suffix+'.tmp')
    if checkpoint:torch.save(data,tmp)
    else:tmp.write_text(json.dumps(data,indent=2)+'\n')
    os.replace(tmp,path)

def bank():
    cases=[]
    for seed in VAL_SEEDS:
        for family in ('road','map_free'):
            for moving in (False,True):
                b,y,src,truth,noise=generate(seed,10000,motion=family,moving=moving,
                                               structured=True,heterogeneous=seed==VAL_SEEDS[-1])
                ref=reference(b,src,truth)
                stamp=np.array([q.time for q in b])
                oracle=apply(b,noise,y)[1]
                cases.append((pack(b),b,y,src,ref,stamp,noise,oracle))
    return cases

def validation(model,cases,anchor=None):
    model.eval()
    sums=np.zeros(13,dtype=float); traces=[]
    with torch.inference_mode():
        for i,(inp,b,y,src,ref,t,no,oracle) in enumerate(cases):
            score=model(*inp);score[:,-1]+=OFFSET
            p=decode(score).numpy()
            x,ready,jump=apply(b,no,p)
            real=src>=0
            use=ready&real
            e=((x[:,:2]-ref)**2).sum(1)
            good=use&(e<.06**2)&(jump<=.06)
            mixed,sustained=identity_diagnostics(p,src,y,t,good,use)
            counts=base.counts(y,p)[:3]
            ok,previous=(use,e) if anchor is None else anchor[i]
            shared=use&ok&oracle
            traces.append((use,e))
            sums+=np.array((real.sum(),use.sum(),good.sum(),sustained,mixed,shared.sum(),e[shared].sum(),
                previous[shared].sum(),(use&(jump>.06)).sum(),*counts,((~real)&ready).sum()))
    n,use,clean,run,mixed,samples,sq,baseline,jumps,tp,fp,fn,clutter=sums.tolist()
    vals=dict(coverage=use/n,clean=clean/n,clean_run=run/n,physical_impurity=mixed/max(1,use),
        matched_rmse=(sq/max(1,samples))**.5,baseline_rmse=(baseline/max(1,samples))**.5,
        shared_reports=int(samples),jump_rate=jumps/max(1,use),pair_f1=2*tp/max(1,2*tp+fp+fn),
        clutter_per_usable=clutter/max(1,use))
    vals['score']=vals['clean']+1.5*vals['clean_run']
    return vals,traces

def eligible(m,base):
    # Do not select a checkpoint that raises clean rate by a large coverage
    # sacrifice, or that materially worsens error/impurity at its own overlap.
    return (m['coverage']>=base['coverage']-.04 and
            m['shared_reports']>=.75*base['shared_reports'] and
            m['matched_rmse']<=1.025*m['baseline_rmse'] and
            m['physical_impurity']<=base['physical_impurity']+.02)

def advance(step,m,control,meta):
    ok=eligible(m,control)
    best=ok and m['score']>meta['best_score']
    if best:
        meta.update(best_score=m['score'],best_step=step)
    material=ok and m['score']>=meta['progress_score']+DELTA
    if material:meta.update(progress_score=m['score'],stale=0)
    else:meta['stale']+=1
    return ok,best,step>=MIN_STEPS and meta['stale']>=PATIENCE

def one_scene(step):
    key=430000+step
    r=np.random.default_rng(key+54)
    n=10000 if step%7==6 else (int(r.integers(2200,5100)) if step%5==4 else int(r.integers(380,1300)))
    return generate(key,n,motion=('road' if step%2==0 else 'map_free'),moving=(step//2)%2==1,
        noise=r.uniform(.009,.024),heterogeneous=step%4==2,structured=step%3!=0)

def run(out,probe=False):
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('A trainer is already running for this output.')
    t0=time.time()
    def status(phase,step,**kw):
        atom(out/'status.json',dict(phase=phase,step=step,pid=os.getpid(),heartbeat=time.time(),**kw))

    status('building_validation',0)
    torch.manual_seed(425435)
    initial=torch.load(HERE/'holistic_masked.pt',weights_only=True)
    model=RelationPartition()
    model.load_state_dict(initial['model'])
    head=MaskedOperator().eval()
    head.load_state_dict(torch.load(HERE/'masked_operator.pt',weights_only=True)['model'])
    head.requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=.00020)
    cases=bank()
    control,anchor=validation(model,cases)
    meta=dict(best_score=control['score'],best_step=0,progress_score=control['score'],stale=0,long_steps=0)
    hist=[dict(step=0,metrics=control,eligible=True,best=True,lr=.00020)]
    step=0
    if (out/'resume.pt').exists():
        resume=torch.load(out/'resume.pt',weights_only=True)
        step=resume['step'];meta=resume['meta'];hist=resume['history']
        model.load_state_dict(resume['model'])
        opt.load_state_dict(resume['optimizer'])
        if resume.get('done'):
            status('plateau',step,best_step=meta['best_step'],stale=meta['stale'])
            return
    else:
        atom(out/'best.pt',dict(model=model.state_dict(),variant='supervised_signed',step=0),True)
        atom(out/'history.json',hist)
    status('training',step,best_step=meta['best_step'],stale=meta['stale'])
    model.train()
    start=step
    while True:
        b,y,*_=one_scene(step)
        raw=inp=pack(b)
        seed=730000+step
        if step%4!=2:
            t,v,mask=raw
            sign=torch.from_numpy(np.random.default_rng(seed).choice([-1.,1.],size=v.shape[:2]).astype(np.float32))
            inp=t,v*sign[...,None],mask
        opt.zero_grad(set_to_none=True)
        supervised=loss(model(*inp),y,np.random.default_rng(seed+200000))
        aux=soft_masked(model,head,raw,np.random.default_rng(seed+400000)) if step%3==0 and len(b)<=2500 else supervised.new_zeros(())
        total=supervised+.20*aux
        if not torch.isfinite(total):raise RuntimeError(f'nonfinite training loss at step {step+1}')
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        step+=1;meta['long_steps']+=int(len(b)==10000)
        if step%20==0:
            status('training',step,best_step=meta['best_step'],stale=meta['stale'],long_steps=meta['long_steps'])
        if step%CHECK_EVERY==0 or (probe and step==start+1):
            status('validating',step,best_step=meta['best_step'])
            m,_=validation(model,cases,anchor)
            ok,best,done=advance(step,m,control,meta)
            if not best and meta['stale'] in (3,6):
                for group in opt.param_groups:group['lr']*=.5
            if best:atom(out/'best.pt',dict(model=model.state_dict(),variant='supervised_signed',step=step),True)
            hist.append(dict(step=step,metrics=m,eligible=ok,best=best,lr=opt.param_groups[0]['lr'],
                             stale=meta['stale'],long_steps=meta['long_steps'],updated=time.time()))
            atom(out/'resume.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,
                                      meta=meta,history=hist,done=done),True)
            atom(out/'history.json',hist)
            print(json.dumps(hist[-1]),flush=True)
            status('plateau' if done else ('smoke_passed' if probe else 'training'),step,best_step=meta['best_step'],
                   stale=meta['stale'],long_steps=meta['long_steps'],elapsed=time.time()-t0)
            if done or probe:return
            model.train()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path);p.add_argument('--probe',action='store_true')
    p.add_argument('--threads',type=int,default=3)
    a=p.parse_args();torch.set_num_threads(a.threads)
    run(a.out,a.probe)
