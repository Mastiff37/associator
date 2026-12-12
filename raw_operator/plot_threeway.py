"""Same-scene before/after measurement associations and matched truth/RTS paths."""
from pathlib import Path
import secrets
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
from audit_scored_iteration import model_from,match_for_reports
from audit_maneuver import angles
from audit_threeway import stage
from audit_rts import grid_states
from independent_plots import COLORS,GRAY
from maneuver import GRID,MOTION
from scored_iteration import roll
from sensor_scene import draw
from sensor_audit import save
from threeway_scene import scene
from tracklet_rms import oracle_paths


def measurement(d,ps,out):
    b,_,_,_,src,_,_,info=d;t=np.array([x.time for x in b]);z=np.array([x.z.item() for x in b])
    k=len(info['operators']);fig,axes=plt.subplots(k,2,figsize=(15,2.6*k+2.25),sharex=True,sharey='row',squeeze=False)
    planted=np.zeros(len(b),bool);planted[[e['index'] for e in info['changes'] if e['kind']=='plant']]=True
    colors=np.array([COLORS[c] if c>=0 else GRAY for c in src])
    for j,p in enumerate(ps):
        mapping=match_for_reports(p,src);dest=np.array([mapping.get(int(g),-1) for g in p])
        for v,a in enumerate(axes[:,j]):
            mask=info['view']==v
            for g in np.unique(p[mask&(p>=0)]):
                ix=np.flatnonzero(mask&(p==g));ix=ix[np.argsort(t[ix],kind='stable')];car=mapping.get(g,-1)
                a.plot(t[ix],z[ix],color=COLORS[car] if car>=0 else GRAY,lw=1.3,alpha=.8,zorder=1)
            a.scatter(t[mask],z[mask],c=colors[mask],s=21,edgecolors='white',linewidths=.35,zorder=2)
            wrong=mask&(src>=0)&(p>=0)&(src!=dest)
            a.scatter(t[wrong],z[wrong],c='crimson',marker='x',s=45,lw=1.35,zorder=3)
            retained=mask&planted&(p>=0)
            a.scatter(t[retained],z[retained],edgecolors='#7b328a',facecolors='none',marker='D',s=50,lw=1.4,zorder=4)
            a.set_xlim(-.6,50.5);a.grid(alpha=.12)
            if j==0:a.set_ylabel(f'Sensor {v+1} · raw z')
        axes[0,j].set_title(['Contaminated starting groups','After two learned passes'][j],weight='bold')
        axes[-1,j].set_xlabel('Elapsed time (s)')
    fig.suptitle(f'The same reports before and after repair · measurement SD {info.get("measurement_sd",.004):.3f}',fontsize=20,weight='bold')
    handles=[Line2D([],[],ls='',marker='o',color=c,label=f'Car {i+1}') for i,c in enumerate(COLORS[:d[5].shape[1]])]
    handles.extend([Line2D([],[],ls='',marker='o',c=GRAY,label='False alarm'),Line2D([],[],ls='',marker='D',markerfacecolor='none',c='#7b328a',label='Planted false alarm still assigned'),Line2D([],[],ls='',marker='x',c='crimson',label='Wrong car')])
    fig.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.5,.95),frameon=False)
    fig.text(.5,.015,'Dots show true identity. Each line joins reports in one group within one sensor. Unassigned reports are unconnected.',ha='center')
    fig.tight_layout(rect=(0,.045,1,.86));fig.savefig(out,dpi=150,bbox_inches='tight');plt.close(fig)


def tracks(d,ps,stages,out,focus=None):
    b,_,_,_,src,states,noise,_=d
    tr=max((x for x in stages[0]['paths']['tracklets'] if x.get('majority',-1)>=0),key=lambda x:x.get('identity_window',0))
    car,when=(tr['majority'],tr.get('identity_time',25.)) if focus is None else focus
    sample=abs(GRID-when)<=3.;tick=np.argmin(abs(GRID-when))
    labels=[src,*ps];curves=[grid_states(b,noise,p,GRID,MOTION) for p in labels]
    fig,axes=plt.subplots(2,3,figsize=(14,8.3));points=[states[sample,car,:2]];full=[states[:,:,:2].reshape(-1,2)]
    for j,(p,sm) in enumerate(zip(labels,curves)):
        a,z=axes[:,j]
        for c in range(states.shape[1]):a.plot(*states[:,c,:2].T,'--',lw=3,c=COLORS[c])
        for _,s in sm.values():a.plot(*s.T,c='#1b1b1b',lw=1.4);full.append(s)
        mapping=match_for_reports(p,src);groups=[g for g,c in mapping.items() if c==car]
        z.plot(*states[sample,car,:2].T,'--',c=COLORS[car],lw=3)
        z.scatter(*states[tick,car,:2],s=50,edgecolors=COLORS[car],facecolors='white',zorder=4)
        if groups:
            g=max(groups,key=lambda g:int((p==g).sum()))
            if g in sm:
                s=sm[g][1];points.append(s[sample]);z.plot(*s[sample].T,c='black',lw=2)
                if np.isfinite(s[tick]).all():
                    z.scatter(*s[tick],s=35,c='black',zorder=4);z.plot(*np.stack((s[tick],states[tick,car,:2])).T,':',color='#963962')
        a.set_title(['Correct-membership RTS','Contaminated starting RTS','Repaired RTS · pass two'][j],weight='bold')
    for axs,pts in zip(axes,[full,points]):
        xy=np.concatenate(pts);xy=xy[np.isfinite(xy).all(1)]
        lo=xy.min(0);hi=xy.max(0);pad=np.maximum(.10*(hi-lo),.012)
        for a in axs:a.set(xlim=(lo[0]-pad[0],hi[0]+pad[0]),ylim=(lo[1]-pad[1],hi[1]+pad[1]),aspect='equal',xlabel='x position');a.grid(alpha=.15)
    axes[0,0].set_ylabel('All cars · y position');axes[1,0].set_ylabel(f'Car {car+1} detail · y position')
    fig.suptitle(f'Truth and RTS · measurement SD {d[-1].get("measurement_sd",.004):.3f} · car {car+1} at {when:g} s',fontsize=19,weight='bold')
    fig.legend(handles=[Line2D([],[],ls='--',lw=3,c=COLORS[c],label=f'Car {c+1} truth') for c in range(states.shape[1])]+[Line2D([],[],c='black',label='RTS estimate')],loc='upper center',bbox_to_anchor=(.5,.93),ncol=4,frameon=False)
    fig.text(.5,.023,'The lower row shows the same time interval. Open circle = truth. Black dot = estimate at the marked time.',ha='center')
    fig.tight_layout(rect=(0,.05,1,.88));fig.savefig(out,dpi=150,bbox_inches='tight');plt.close(fig)
    return dict(car=car,time=when)


@torch.inference_mode()
def entry(path,out,measurement_sd=None,root=None):
    m,ck=model_from(path);torch.set_num_threads(1)
    if root is None:root=secrets.randbits(30)
    sd=measurement_sd if measurement_sd is not None else ck.get('measurement_sd',.004)
    for seed in draw(root,10,0,256):
        if seed%4!=3:continue
        d=scene(seed,ck['fraction'],measurement_sd=sd)
        if any(np.any(valid&(abs(a)>=np.pi/4)) for a,valid in (angles(s[:,:2]) for s in d[5].transpose(1,0,2))):break
    else:raise ValueError('No turning scene in plot stream')
    out.parent.mkdir(parents=True,exist_ok=True)
    p,e,_=roll(m,d,2);oracle=oracle_paths(d);s=[stage(d,h,v,oracle) for h,v in zip(p,e)]
    measurement(d,[p[0],p[-1]],out.with_name(out.stem+'_measurements.png'))
    focus=tracks(d,[p[0],p[-1]],s,out)
    if measurement_sd is not None or 'measurement_sd' in ck:
        from audit_measurement_noise import plot_residuals
        plot_residuals(scene(seed,ck['fraction'],measurement_sd=.004),d,out.with_name(out.stem+'_residuals.png'))
    save(out.with_suffix('.json'),dict(root=root,seed=seed,measurement_sd=sd,R=sd**2,changes=d[-1]['changes'],stages=s,focus=focus))
