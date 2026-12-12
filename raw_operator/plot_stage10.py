"""Predetermined one-pass plots; independent seeds locked to qualified checkpoints."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from unknown_iterate import variable_scene
from slot_bridge import SlotPass, rollout
from stage10 import FIRST, MIXED10_DEV, MIXED10_FINAL, REFINE10_DEV, FutureSlotPass, UncertaintySlotPass, stage_case, evaluate, qualified, attribution
from kalman import apply
import batch_trajectory as trajectory
from batch_anchor import model_for as anchor_model, DEV as ANCHOR_DEV, FINAL as ANCHOR_FINAL, AFFINITY_DEV, AFFINITY_FINAL


def load(path):
    c=torch.load(path,weights_only=True)
    m=anchor_model(c.get('variant','main')) if c.get('batch_anchor',False) else UncertaintySlotPass() if c.get('direction_uncertainty',False) else FutureSlotPass() if c.get('future',False) else SlotPass()
    m.load_state_dict(c['model'])
    if c.get('robust_fit',False): m.fit_contamination=.05
    return m.eval(),c


@torch.inference_mode()
def make(path,out,control=None,independent=False,*,dev_seeds=None,measurement_sd=None,plot_root=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(2)
    metadata=torch.load(path,weights_only=True)
    if metadata.get('threeway'):
        from plot_threeway import entry
        return entry(path,out,measurement_sd=measurement_sd,root=plot_root)
    if measurement_sd is not None or plot_root is not None:raise ValueError('Noise and plot root options apply to three-way vehicle checkpoints')
    if metadata.get('arm') in ('scored','control') and 'assign.weight' in metadata.get('model',{}):
        if independent or control or dev_seeds is not None:raise ValueError('Use a fresh scored rollout plot')
        from audit_scored_iteration import plot_entry
        return plot_entry(path,out)
    model,meta=load(path)
    if meta.get('variant') in ('sensor-local','sensor-peer','sensor-cross-view'):
        if independent or control or dev_seeds is not None:
            raise ValueError('Use a fresh plot draw for this checkpoint')
        from sensor_audit import save
        from independent_plots import plot
        import secrets
        root=secrets.randbits(30)
        out.parent.mkdir(parents=True, exist_ok=True)
        receipt=plot(model,root,out)
        save(out.with_suffix('.json'),dict(root=root,**receipt))
        return
    if meta.get('variant','').startswith('maneuver-'):
        if control is not None or dev_seeds is not None:
            raise ValueError('The maneuver audit pairs correct and repaired assignments on its fixed scenes')
        from audit_maneuver import run
        return run(path,out.with_suffix('.json'),independent)
    stage=meta.get('stage',10)
    passes=1 if stage==10 else 2
    mixed=meta.get("wrong_tracks",False)
    base=(MIXED10_DEV if mixed else FIRST) if stage==10 else (555000 if mixed else 551000)
    if meta.get('refine',False): base=REFINE10_DEV
    if meta.get('batch_anchor',False): base=AFFINITY_DEV if meta.get('variant','main') in AFFINITY_FINAL else ANCHOR_DEV
    if meta.get('variant') in trajectory.FINAL: base=trajectory.development_bank(meta['variant'])
    if dev_seeds is not None:
        if independent:
            raise ValueError('Independent examples must remain predetermined.')
        if len(dev_seeds) != 3 or not all(base <= seed < base + 96 and seed%4 for seed in dev_seeds):
            raise ValueError('Use three positive-count seeds from the current development bank.')
    if independent:
        if meta['phase']!='validation_gate':raise SystemExit('Independent scenes are locked.')
        base=(AFFINITY_FINAL.get(meta.get('variant','main'),ANCHOR_FINAL) if meta.get('batch_anchor',False) else
              568000 if meta.get('direction_uncertainty',False) else
              569000 if meta.get('stream')==856000 else
              (565000 if meta.get('hard',False) else 566000) if meta.get('refine',False) else
              562000 if meta.get('robust_fit',False) else
              563000 if stage==10 and mixed and meta.get('stream')==816000 else
              MIXED10_FINAL if stage==10 and mixed else
              557000 if meta.get('identity_focus',False) else
              558000 if mixed and meta.get('stream')==776000 else
              556000 if mixed else
              553000 if stage==20 and meta.get('hard',False) else
              554000 if stage==20 and meta.get('stream')==746000 else
              552000 if stage==20 else 549000 if meta.get('future',False)
              else 550000 if meta.get('stream',716000)==726000 else 548000)
        if meta.get('variant') in trajectory.FINAL: base=trajectory.FINAL[meta['variant']]
        report=evaluate(model,start=base,fraction=stage/100,passes=passes,wrong_tracks=mixed)
        replay=evaluate(model,start=base,fraction=.10,passes=1) if stage==20 or mixed else None
        out.with_suffix('.json').write_text(json.dumps(dict(step=meta['step'],seed_start=base,stage=stage,
                 gate=qualified(report) and (replay is None or qualified(replay)),result=report,replay=replay),indent=2))
    prior,prior_meta=load(control) if control else (None,{})
    fig,axes=plt.subplots(3,4 if prior or stage==20 else 3,figsize=(12,8),layout='constrained')
    for row,seed in enumerate(dev_seeds or range(base+1,base+4)):
        b,raw,h,y=stage_case(seed,fraction=stage/100,wrong_tracks=mixed)
        _,source,truth=variable_scene(seed,seed%4)
        t=np.array([r.time for r in b]);xref=truth(np.linspace(0,50,201))
        palette={int(y[source==i][0]):plt.get_cmap('tab10')(i) for i in range(seed%4)}
        def partition(m):
            if hasattr(m,'predict_partition'):
                return None,m.predict_partition(raw,h),-1
            history,pred=rollout(m,b,raw,h,passes=passes)
            return history,pred,12
        trace,pred,pred_clutter=partition(model)
        clutters=[12]*axes.shape[1]
        clutters[-1]=pred_clutter
        if stage==20:
            cols=(y,h,trace[0][0].argmax(1),pred)
            titles=('Correct assignments KF','20% corrupted input KF' if mixed else '20% erased input KF','After first pass KF','After second pass KF')
        elif prior is None:
            cols=(y,h,pred);titles=('Correct assignments KF','10% corrupted input KF' if mixed else '10% erased input KF','After one pass KF')
        else:
            _,p,prior_clutter=partition(prior)
            clutters[2]=prior_clutter
            cols=(y,h,p,pred)
            if meta.get('batch_anchor',False):
                from_variant={'candidate-presence':'Candidate presence KF','presence-control':'Matched control KF','predictive-readout':'Report-deletion readout KF','smooth-readout':'Matched in-sample readout KF','basis-readout':'Learned basis readout KF','basis-readout-blind':'Without projection input KF','trajectory':'Shared trajectory KF','trajectory-blind':'Without projection input KF','raw-affinity':'Raw-only affinity KF','seeded-affinity':'Assignment-aware affinity KF'}
                titles=('Correct assignments KF','10% corrupted input KF',
                        from_variant.get(prior_meta.get('variant'),'Reference KF'),
                        from_variant.get(meta.get('variant'),'Batch anchor KF'))
            elif meta.get('refine',False):
                titles=('Correct assignments KF','10% corrupted input KF',
                        'Matched control KF','Uncertainty-aware KF' if meta.get('direction_uncertainty',False) else 'Hard-example training KF')
            elif mixed:
                titles=('Correct assignments KF','10% corrupted input KF',
                        'Ordinary evidence KF','Contamination-aware KF')
            else:
                titles=('Correct assignments KF','10% erased input KF','Forward-only KF','With reverse evidence KF')
        for j,(ax,values) in enumerate(zip(axes[row],cols)):
            z=values.numpy();labels=np.where(z==clutters[j],-1,z)
            est,valid,_=apply(b,[np.array([.004]) for _ in b],labels)
            matched,_,_=attribution(z,y.numpy(),12,pred_clutter=clutters[j])
            for v in xref.transpose(1,0,2):ax.plot(*v.T,'--',c='.55',lw=.8)
            for lab in np.unique(labels[labels>=0]):
                ix=np.flatnonzero((labels==lab)&valid);ix=ix[t[ix].argsort()]
                if len(ix):ax.plot(*est[ix,:2].T,'.-',c=palette.get(int(matched[ix[0]]),'.35'),ms=2,lw=.8)
            ax.set(aspect='equal',xlim=(xref[:,:,0].min()-.18,xref[:,:,0].max()+.18),
                   ylim=(xref[:,:,1].min()-.18,xref[:,:,1].max()+.18))
            if row==0:ax.set_title(titles[j])
            if j==0:ax.set_ylabel(f'{seed%4} vehicles' + (f' / {seed}' if dev_seeds else ''))
    corruption='corrupted' if mixed else 'erased'
    fig.suptitle(f'{stage}% {corruption} assignments, {passes} pass(es) | {"Independent" if independent else "Validation"} | step {meta["step"]}')
    fig.savefig(out,dpi=145)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--control',type=Path);p.add_argument('--independent',action='store_true')
    p.add_argument('--dev-seeds', type=int, nargs=3, help='Plot three fixed cases in the checkpoint development bank.')
    p.add_argument('--measurement-sd',type=float,help='Genuine scalar report standard deviation for three-way scenes')
    p.add_argument('--plot-root',type=int,help='Replay the turning draw from a saved three-way plot receipt')
    a=p.parse_args();make(a.checkpoint,a.output,a.control,a.independent,dev_seeds=a.dev_seeds,measurement_sd=a.measurement_sd,plot_root=a.plot_root)
