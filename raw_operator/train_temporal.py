"""Matched continuation for temporal track-query affinities."""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from core import pack
from relation import RelationPartition
from temporal_query import TemporalRelation
from masked_operator import MaskedOperator
from train_holistic import soft_masked,training_inputs
from run import loss

def expected_pair_counts(p,y):
    """Expected TP, predicted and true pair counts, excluding self-pairs."""
    yy=np.asarray(y)
    ids=np.unique(yy[yy>=0])
    group=torch.as_tensor(yy[:,None]==ids,dtype=p.dtype,device=p.device)
    mass=group.T@p
    pair_mass=lambda a,diag:(a.square().sum()-diag)*.5
    actual=pair_mass(group.sum(0),group.sum())
    predicted=pair_mass(p.sum(0),p.square().sum())
    correct=pair_mass(mass,p[torch.as_tensor(yy>=0,device=p.device)].square().sum())
    return correct.clamp_min(0.),predicted.clamp_min(0.),actual

def pair_loss(logits,y):
    tp,assumed,true=expected_pair_counts(logits.softmax(1)[:,:-1],y)
    return -( (2*tp+1)/(assumed+true+1) ).clamp_min(1e-6).log()

def train(mode,dst,steps,seed):
    torch.manual_seed(7451)
    model=TemporalRelation() if mode!='control' else RelationPartition()
    here=Path(__file__).resolve().parent
    source=torch.load(here/'holistic_masked.pt',weights_only=True)
    mismatch=model.load_state_dict(source['model'],strict=mode=='control')
    if mismatch.unexpected_keys or (mode!='control' and set(mismatch.missing_keys)!={'temporal_key.weight','temporal_slot.weight','temporal_slot.bias'}):
        raise RuntimeError(str(mismatch))
    head=MaskedOperator().eval()
    head.load_state_dict(torch.load(here/'masked_operator.pt',weights_only=True)['model'])
    head.requires_grad_(False)
    main=[];extra=[]
    for name,x in model.named_parameters():
        (extra if name.startswith('temporal_') else main).append(x)
    opt=torch.optim.AdamW([{'params':main,'lr':.00020},{'params':extra,'lr':.00048}])
    rng,pair,aug,aux=(np.random.default_rng(seed+j) for j in (31,77,203,509))
    before=time.monotonic();history=[]
    for i in range(steps):
        b,y,*_=training_inputs(seed,i,rng)
        raw=inp=pack(b)
        if i%4!=2:
            t,v,m=inp
            signs=torch.from_numpy(aug.choice([-1.,1.],size=v.shape[:2]).astype(np.float32))
            inp=t,v*signs[...,None],m
        opt.zero_grad(set_to_none=True)
        logits=model(*inp)
        sup=loss(logits,y,pair)
        a=soft_masked(model,head,raw,aux) if i%3==0 and len(y)<=2500 else sup.new_zeros(())
        full_pair=pair_loss(logits,y) if mode=='temporal_pair' else sup.new_zeros(())
        (sup+.20*a+.24*full_pair).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        history.append((float(sup.detach()),float(a.detach()),len(y)))
        if i%40==39 or i+1==steps:
            tmp=dst.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(),variant='temporal_query' if mode!='control' else 'supervised_signed',
                            scenes=i+1,complete=(i+1==steps),seed=seed),tmp)
            tmp.replace(dst)
            print(i+1,np.mean(history,0).round(4),round(time.monotonic()-before,1),flush=True)
            history=[]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('control','temporal','temporal_pair'));p.add_argument('output',type=Path)
    p.add_argument('--steps',type=int,default=280);p.add_argument('--seed',type=int,default=411000)
    a=p.parse_args();torch.set_num_threads(2);train(a.mode,a.output,a.steps,a.seed)
