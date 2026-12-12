"""One whole-set learned partition; every raw report is a possible anchor."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

import batch_trajectory as trajectory
from core import ReportEncoder
from easy_consensus import atomic


DEV = 576000
FINAL = 577000
STREAM = 876000
AFFINITY_STREAM = 906000
AFFINITY_DEV = 578000
AFFINITY_FINAL = {"raw-affinity":579000,"seeded-affinity":580000}


class RelationAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.same = nn.Parameter(torch.zeros(heads))
        self.edge_bias = None
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, d))

    def forward(self, x, previous_equal, *, learned_edges=None):
        n, d = x.shape
        q,k,v = self.qkv(self.norm(x)).reshape(n,3,self.heads,d//self.heads).permute(1,2,0,3)
        # All reports can exchange messages. The old label is only an optional
        # learned bias; no masks restrict candidate pair compatibility.
        bias = self.same[:,None,None]*previous_equal[None].to(x.dtype)
        if learned_edges is not None:
            bias = bias + self.edge_bias[:,None,None]*learned_edges[None]
        out = F.scaled_dot_product_attention(q,k,v,attn_mask=bias).transpose(0,1).reshape(n,d)
        x = x + self.out(out)
        return x + self.ff(x)


class BatchAnchor(nn.Module):
    def __init__(self, width=64, depth=3, heads=4):
        super().__init__()
        self.embed = ReportEncoder(4,width)
        self.seed = nn.Embedding(2,width)
        self.layers = nn.ModuleList(RelationAttention(width,heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width,width)
        self.key = nn.Linear(width,width)
        self.relationship = nn.Linear(width,32)
        self.relationship_shift = nn.Parameter(torch.tensor(-1.0))
        self.representative = nn.Linear(width,1)
        self.clutter = nn.Linear(width,1)
        self.same_edge = nn.Parameter(torch.zeros(()))

    def forward(self, raw, previous):
        t,zj,valid = raw
        assigned = previous!=12
        same = assigned[:,None] & assigned[None,:] & (previous[:,None]==previous[None,:])
        x = .5*(self.embed(t,zj,valid)+self.embed(t,-zj,valid))+self.seed(assigned.long())
        for layer in self.layers:
            x = layer(x,same)
        x = self.norm(x)
        p = self.representative(x).squeeze(-1)
        relation = self.relationship(x)
        edges = relation@relation.T / relation.shape[1]**.5 + self.relationship_shift
        anchors = self.query(x)@self.key(x).T / x.shape[1]**.5
        anchors = anchors + edges + p[None,:] + self.same_edge*same.to(x.dtype)
        return torch.cat((anchors,self.clutter(x)),dim=1),p,edges

    def predict_partition(self, raw, previous):
        logits,_,_ = self(raw,previous)
        pred = logits.argmax(1)
        return pred.masked_fill(pred==len(pred),-1)


class SplitAffinityBatchAnchor(BatchAnchor):
    """Separate affinity supervision from the labels-aware partition decoder."""
    def __init__(self, *, seeded_affinity=False):
        super().__init__()
        self.seeded_affinity = seeded_affinity
        self.affinity_norm = nn.LayerNorm(self.norm.normalized_shape)
        self.affinity_seed = nn.Embedding(2,self.norm.normalized_shape[0])
        self.layers[-1].edge_bias = nn.Parameter(torch.zeros(self.layers[-1].heads))

    def raw_affinity(self, raw, previous):
        t,zj,valid = raw
        assigned = previous!=12
        same = assigned[:,None] & assigned[None,:] & (previous[:,None]==previous[None,:])
        x = .5*(self.embed(t,zj,valid)+self.embed(t,-zj,valid))
        if self.seeded_affinity:
            x = x+self.affinity_seed(assigned.long())
        else:
            same = torch.zeros_like(same)
            # A constant intercept in the same-size parameterization.
            x = x+self.affinity_seed.weight[0]
        for layer in self.layers[:-1]:
            x = layer(x,same)
        r = self.relationship(self.affinity_norm(x))
        edges = r@r.T / r.shape[1]**.5 + self.relationship_shift
        return x,edges

    def forward(self, raw, previous):
        x,edges = self.raw_affinity(raw,previous)
        assigned=previous!=12
        same=assigned[:,None] & assigned[None,:] & (previous[:,None]==previous[None,:])
        # The affinity network gets only the truth-pair loss. The decoder
        # cannot teach it to copy provisional labels via a loss shortcut.
        x=self.norm(self.layers[-1](x.detach()+self.seed(assigned.long()),same,learned_edges=edges.detach()))
        p=self.representative(x).squeeze(-1)
        anchors=self.query(x)@self.key(x).T / x.shape[1]**.5
        anchors=anchors+edges.detach()+p[None,:]+self.same_edge*same.to(x.dtype)
        return torch.cat((anchors,self.clutter(x)),dim=1),p,edges


def model_for(variant):
    if variant=="sensor-cross-view":
        from cross_view_model import CrossViewReadout
        return CrossViewReadout()
    if variant=="sensor-peer":
        from peer_model import PeerReadout
        return PeerReadout()
    if variant=='sensor-local':
        from sensor_model import SensorReadout
        return SensorReadout()
    if variant == 'maneuver-rival':
        from maneuver_model import RivalReadout
        return RivalReadout()
    if variant == 'maneuver-derivative':
        from maneuver_model import ManeuverReadout
        return ManeuverReadout()
    if variant == 'maneuver-control':
        return trajectory.PresenceReadout()
    if variant in trajectory.PRESENCE_VARIANTS:
        return trajectory.PresenceReadout(use_presence=variant=='candidate-presence')
    if variant in ('predictive-readout', 'smooth-readout'):
        return trajectory.NeuralBasisReadout(deleted=variant=='predictive-readout')
    if variant in ('basis-readout', 'basis-readout-blind'):
        return trajectory.NeuralBasisReadout(projected=variant=='basis-readout')
    if variant in trajectory.FINAL:
        return trajectory.BatchTrajectory(projected=variant=='trajectory')
    if variant=='main':return BatchAnchor()
    if variant in AFFINITY_FINAL:
        return SplitAffinityBatchAnchor(seeded_affinity=variant=='seeded-affinity')
    raise ValueError('Unknown batch-anchor variant')


def supervised(output, truth):
    logits, activation, edges = output
    labels = torch.unique(truth[truth!=12])
    valid = truth!=12
    n = len(truth)
    target = torch.full_like(truth,n)
    present = torch.zeros_like(activation)
    logp = logits.log_softmax(1)
    if len(labels):
        with torch.no_grad():
            # Choose a representative by minimum whole-track loss, not by
            # source identity, temporal order, or geometry. A representative
            # need not be a physical member; its index is just a label.
            costs = torch.stack([-logp[truth==g,:n].sum(0) for g in labels])
            rows,cols = linear_sum_assignment(costs.detach().cpu().numpy())
            for row,col in zip(rows,cols):
                target[truth==labels[row]] = int(col)
            present[cols] = 1.
    aux = F.softplus(activation[~present.bool()]).mean() if (~present.bool()).any() else activation.sum()*0.
    if present.any():
        aux = .5*(aux+F.softplus(-activation[present.bool()]).mean())
    pair_target = (truth[:,None]==truth[None,:]) & valid[:,None] & valid[None,:]
    nonself = ~torch.eye(n,dtype=torch.bool,device=truth.device)
    a,b = edges[pair_target & nonself], edges[~pair_target & nonself]
    edge = torch.stack([v for v in (F.softplus(-a).mean() if a.numel() else None,
                                    F.softplus(b).mean() if b.numel() else None) if v is not None]).mean() if n>1 else edges.sum()*0.
    return F.nll_loss(logp,target)+.2*aux+.25*edge


def run(out, limit=None, *, variant="main"):
    from stage10 import stage_case, evaluate, qualified, score
    torch.set_num_threads(2)
    torch.manual_seed(274621)
    out.mkdir(parents=True,exist_ok=True)
    model = model_for(variant)
    stream, dev = (STREAM, DEV) if variant=="main" else (AFFINITY_STREAM,AFFINITY_DEV)
    train_loss = supervised
    if variant in trajectory.FINAL:
        stream = trajectory.BASIS_STREAM if variant.startswith("basis-readout") else trajectory.STREAM
        dev = trajectory.development_bank(variant)
        train_loss = trajectory.objective
    if limit is None:
        limit = 8000 if variant in trajectory.FINAL else 24000
    continuation = variant in ('predictive-readout', 'smooth-readout')
    if continuation:
        stream = trajectory.PREDICTIVE_STREAM
    presence_run = variant in trajectory.PRESENCE_VARIANTS
    if presence_run:
        stream = trajectory.PRESENCE_STREAM
    opt = torch.optim.AdamW(model.parameters(), lr=.00035)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ck = out/'resume.pt'
        first,active,hits,stale,best = 0,0.,0,0,float('inf')
        if ck.exists():
            c = torch.load(ck,weights_only=True)
            if not c.get('batch_anchor') or c.get('stream')!=stream or c.get('variant','main')!=variant:
                raise ValueError('Incompatible checkpoint')
            if c['phase']!='training':return
            first,active,hits,stale,best = (c[k] for k in ('step','active','hits','stale','best'))
            model.load_state_dict(c['model'])
            opt.load_state_dict(c['opt'])
        elif continuation:
            source = Path(__file__).parent/'batch_basis_readout_run'/'resume.pt'
            parent = torch.load(source, weights_only=True)
            if (parent['variant'], parent['step'], parent['phase']) != ('basis-readout', 8000, 'plateau'):
                raise ValueError('Expected the preregistered terminal basis readout')
            model.load_state_dict(parent['model'])
            # Both arms begin with a stronger learned prior on nonlinear
            # coefficients. Intercept and linear components retain their prior.
            with torch.no_grad():
                model.log_ridge.view(model.basis_size, model.state_dim)[2:].fill_(-.7)
        elif presence_run:
            source = Path(__file__).parent/'batch_smooth_readout_run'/'resume.pt'
            parent = torch.load(source, weights_only=True)
            if (parent['variant'], parent['step'], parent['phase']) != ('smooth-readout', 8000, 'plateau'):
                raise ValueError('Expected the terminal smoothing control')
            inherited = model.state_dict()
            inherited.update(parent['model'])
            if set(inherited)-set(parent['model']) != {k for k in inherited if k.startswith('existence.')}:
                raise ValueError('Unexpected parameter difference from smoothing parent')
            model.load_state_dict(inherited)
        start = time.monotonic()
        for step in range(first+1,limit+1):
            model.train()
            r = (step-1)%20
            _,raw,h,y = stage_case(stream+step,clean=r<3,fraction=.10,wrong_tracks=r>=7)
            logits = model(raw,h)
            loss = train_loss(logits,y)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            if step%400 and step!=limit:continue
            val = evaluate(model,start=dev,fraction=.10,wrong_tracks=True)
            replay = evaluate(model,start=dev,fraction=.10)
            elapsed = active+time.monotonic()-start
            hits = hits+1 if qualified(val) and qualified(replay) else 0
            objective = score(val)+score(replay)
            better = objective < best-1
            if better: best,stale = objective,0
            else: stale+=1
            if stale in (8,12):
                for group in opt.param_groups:group['lr']*=.5
            phase = 'validation_gate' if hits>=3 and step>=2000 else 'plateau' if stale>=18 or step==limit else 'training'
            state = dict(batch_anchor=True, variant=variant, stream=stream,stage=10,wrong_tracks=True,step=step,active=elapsed,
                         hits=hits,stale=stale,best=best,phase=phase,model=model.state_dict(),opt=opt.state_dict())
            if better:atomic(state,out/'best.pt')
            atomic(state,ck)
            print(json.dumps(dict(step=step,active=elapsed,hits=hits,stale=stale,phase=phase,
                                  passes=1, validation=val,replay_validation=replay)),flush=True)
            if phase!='training':return


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    p.add_argument('--limit',type=int,default=None)
    p.add_argument('--variant',choices=('main',*AFFINITY_FINAL,*trajectory.FINAL,'maneuver-derivative','maneuver-control','maneuver-rival','sensor-local','sensor-peer','sensor-cross-view','scored-iteration','scored-contrast','scored-recurrent','scored-directional','threeway10','threeway15','threeway15-noise'),default='main')
    a=p.parse_args()
    if a.variant=='threeway15-noise':
        from train_threeway import train
        train(a.out or Path(__file__).parent/'threeway15_noise_run',.15,a.limit,mixed_noise=True)
    elif a.variant in ('threeway10','threeway15'):
        from train_threeway import train
        train(a.out or Path(__file__).parent/(a.variant+'_run'),int(a.variant[-2:])/100,a.limit)
    elif a.variant=='scored-directional':
        from train_directional import train
        train(a.out or Path(__file__).parent/'scored_directional_run',a.limit)
    elif a.variant in ('scored-iteration','scored-contrast','scored-recurrent'):
        from train_scored_iteration import train
        train(a.out or Path(__file__).parent/(a.variant.replace('-','_')+'_run'),a.limit,refine=a.variant!='scored-iteration',recurrent=a.variant=='scored-recurrent')
    elif a.variant in ('sensor-peer','sensor-cross-view'):
        from train_peer import train
        train(a.out or Path(__file__).parent/(a.variant.replace('-','_')+'_run'),a.limit,a.variant)
    elif a.variant=='sensor-local':
        from train_sensor import train
        train(a.out or Path(__file__).parent/'sensor_local_run',a.limit)
    elif a.variant.startswith('maneuver-'):
        from train_maneuver import train
        if a.limit is not None and a.limit!=4000:
            p.error('The registered maneuver screen uses 4000 batches')
        train(a.out or Path(__file__).parent/(a.variant.replace('-','_')+'_run'),a.variant)
    else:
        run(a.out or Path(__file__).parent/'batch_anchor_run',limit=a.limit,variant=a.variant)
