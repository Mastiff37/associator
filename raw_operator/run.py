import argparse,json,math,time
import numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F
from core import pack,RawPartition,decode
from simulator import generate,base
from kalman import apply,reference

def loss(l,y,rng):
    n=len(y);q=l.shape[1]-1
    unique=np.unique(y[y>=0])
    mat=torch.from_numpy((y[:,None]==unique).astype(np.float32))
    labels=torch.full((len(y),),q,dtype=torch.long)
    p=l.softmax(1)[:,:q]
    dice_loss=0.
    if len(unique):
        weight=mat.sum(0)
        dice=2*(p.T@mat)/(p.sum(0)[:,None]+weight[None]).clamp_min(1e-6)
        with torch.no_grad():
            row,col=map(torch.from_numpy,linear_sum_assignment(
                (-(l.log_softmax(1)[:,:q].T@mat)/weight-2*dice).numpy()))
            hit=mat[:,col]
            labels=torch.where(hit.any(1),row[hit.argmax(1)],labels)
        dice_loss=1-dice[row,col].mean()
    a=rng.integers(0,n,1000);b=rng.integers(0,n,1000)
    keep=a!=b
    a,b=a[keep],b[keep]
    same=torch.from_numpy((y[a]>=0)&(y[a]==y[b]))
    score=(p[a]*p[b]).sum(1)
    bp=-(score[same]).clamp_min(1e-5).log().mean() if same.any() else 0.
    bn=-(1-score[~same]).clamp_min(1e-5).log().mean() if (~same).any() else 0.
    return F.cross_entropy(l,labels)+.5*dice_loss+.20*(bp+bn)

def train(steps,path,neighborhood):
    torch.manual_seed(29201)
    rng=np.random.default_rng(27119)
    m=RawPartition(neighborhood=neighborhood)
    opt=torch.optim.AdamW(m.parameters(),lr=.0009)
    losses=[];start=time.monotonic()
    for i in range(steps):
        n=int(rng.integers(210,450)) if i%12 else int(rng.integers(600,980))
        b,y,*_=generate(377000+i,n,motion='road' if i%2==0 else 'map_free',
                         noise=rng.uniform(.009,.020),heterogeneous=i%4==0,structured=i%3!=0)
        inputs=pack(b)
        opt.zero_grad(set_to_none=True)
        v=loss(m(*inputs),y,rng)
        v.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
        losses.append(float(v.detach()))
        if (i+1)%50==0 or i+1==steps:
            print(i+1,round(np.mean(losses),4),round(time.monotonic()-start,2),flush=True)
            losses.clear()
            tmp=path.with_suffix('.tmp')
            torch.save(dict(model=m.state_dict(),scenes=i+1,complete=i+1==steps,neighborhood=neighborhood),tmp);tmp.replace(path)

def evaluate(weight,dest,n,scenes):
    ck=torch.load(weight,map_location='cpu',weights_only=True)
    m=RawPartition(neighborhood=ck.get("neighborhood",False)).eval()
    m.load_state_dict(ck['model'])
    rows=[]
    for dyn in ['road','map_free']:
        for i in range(scenes):
            seed=379000+i
            b,y,src,tr,noise=generate(seed,n,motion=dyn,noise=.014,heterogeneous=i%3==2,structured=i%3!=0)
            with torch.inference_mode(): pred=decode(m(*pack(b))).numpy()
            r=reference(b,src,tr)
            u,o,j=apply(b,noise,pred);v,p,k=apply(b,noise,y)
            true=src>=0
            use=o&true; common=use&p; ora=p&true
            sq=lambda value,mask:float(np.sum((value[mask,:2]-r[mask])**2))
            row=dict(n=n,seed=seed,motion=dyn,counts=base.counts(y,pred).tolist(),
                 coverage=int(use.sum()),oracle_coverage=int(ora.sum()),real=int(true.sum()),
                 squared_error=sq(u,use),oracle_squared_error=sq(v,ora),common=int(common.sum()),
                 shared_sq=sq(u,common),oracle_shared_sq=sq(v,common),jumps=int((use&(j>.06)).sum()),
                 oracle_jumps=int((ora&(k>.06)).sum()))
            rows.append(row)
            dest.write_text(json.dumps(dict(scenes_trained=ck['scenes'],rows=rows),indent=2)+'\n')
            metric=base.metrics(row['counts'])
            print(n,dyn,seed,round(metric['pair']['f1'],3),round(use.sum()/max(1,true.sum()),3),
                  round(math.sqrt(row['shared_sq']/max(1,row['common'])),3),
                  round(math.sqrt(row['oracle_shared_sq']/max(1,row['common'])),3),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train','eval'])
    d=Path(__file__).resolve().parent
    p.add_argument('--weights',type=Path,default=d/'raw.pt')
    p.add_argument('--output',type=Path,default=d/'results.json')
    p.add_argument('--neighborhood',action='store_true')
    p.add_argument('--steps',type=int,default=540)
    p.add_argument('--n',type=int,default=1000);p.add_argument('--scenes',type=int,default=4)
    a=p.parse_args();torch.set_num_threads(3)
    if a.action=='train':train(a.steps,a.weights,a.neighborhood)
    else:evaluate(a.weights,a.output,a.n,a.scenes)
