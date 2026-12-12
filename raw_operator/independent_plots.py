"""Inspect a single rich scene in the raw measurement and physical track domains."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
from audit_maneuver import angles
from audit_rts import grid_states
from maneuver import GRID,MOTION
from sensor_audit import rates,metrics
from sensor_scene import independent_scene,draw
from stage10 import attribution
from kalman import apply

COLORS=['#0072b2','#d55e00','#00865e']
GRAY='#777777'


def inspect_scene(model,data):
    b,x,h,y,src,states,noise,info=data
    with torch.inference_mode():
        p=model.predict_partition(x,h).numpy()
    ys=y.numpy()
    truth_id={int(ys[src==i][0]):i for i in range(states.shape[1])}
    mapped=attribution(p,ys,12,pred_clutter=-1)[0]
    dest=np.array([truth_id.get(int(v),-1) for v in mapped])
    wrong=(p>=0)&(src>=0)&(dest!=src)
    clutter=(p>=0)&(src<0)
    return p,dest,wrong,clutter


def diagnose(data,p,dest,wrong):
    b,x,h,y,src,states,noise,info=data
    t=np.array([r.time for r in b]);v=info['view'];rows=[]
    for i in np.flatnonzero(wrong):
        c,d=src[i],dest[i]
        if d<0:continue
        tick=round(t[i]/.25)
        sep=lambda j:float(abs((j@(states[tick,c,:4]-states[tick,d,:4])).item())/.004)
        # Determine which other operators actually supplied reports for BOTH
        # cars nearby. Truth is confined to this diagnostic.
        other=[j for j in range(len(info['operators'])) if j!=v[i] and
               all(np.any((src==q)&(v==j)&(abs(t-t[i])<=1.5)) for q in (c,d))]
        measured=[]
        for j in other:
            times_a=set(t[(src==c)&(v==j)&(abs(t-t[i])<=1.5)])
            times_b=set(t[(src==d)&(v==j)&(abs(t-t[i])<=1.5)])
            common=times_a & times_b
            if common:
                at=min(common,key=lambda a:(abs(a-t[i]),a))
                vals=[b[np.flatnonzero((src==q)&(v==j)&(t==at))[0]].z.item() for q in (c,d)]
                measured.append(dict(sensor=j,time=at,separation_sigma=abs(vals[0]-vals[1])/.004))
        peers=np.flatnonzero((v==v[i])&(t==t[i])&(src==d))
        rows.append(dict(report=int(i),time=float(t[i]),actual=int(c),assigned=int(d),sensor=int(v[i]),
            own_sigma=sep(b[i].J),other_sigma=[sep(info['operators'][j]) for j in other],
            other_observed=measured, duplicate_assigned=bool(np.any(p[peers]==p[i])),peer_present=bool(len(peers))))
    return rows


@torch.inference_mode()
def plot(model,root,out):
    for seed in draw(root,10,0,256):
        if seed%4!=3:continue
        data=independent_scene(seed)
        if any(np.any(m&(abs(a)>=np.pi/4)) for a,m in (angles(q[:,:2]) for q in data[5].transpose(1,0,2))):break
    else:raise ValueError('No turning draw')
    return render(model,data,seed,out)


@torch.inference_mode()
def render(model,data,seed,out):
    b,x,h,y,src,states,noise,info=data
    p,dest,wrong,clutter=inspect_scene(model,data)
    time=np.array([r.time for r in b]);z=np.array([r.z[0] for r in b])
    colors=np.array([GRAY if c<0 else COLORS[c] for c in src])
    groups=np.unique(p[p>=0])
    def group_color(g):
        c=dest[np.flatnonzero(p==g)[0]]
        return COLORS[c] if c>=0 else GRAY
    plt.rcParams.update({'font.size':12,'axes.titlesize':14,'axes.labelsize':12,'axes.spines.top':False,'axes.spines.right':False})
    k=len(info['operators'])
    fig,axs=plt.subplots(k,1,figsize=(12,2.45*k+1.65),sharex=True)
    fig.subplots_adjust(top=1-1.27/fig.get_figheight(),bottom=.75/fig.get_figheight(),hspace=.38)
    fig.suptitle('Which reports did the model connect?',x=.09,y=.988,ha='left',fontsize=20,weight='bold')
    handles=[Line2D([],[],marker='o',lw=0,color=c,label=f'Car {i+1}') for i,c in enumerate(COLORS[:states.shape[1]])]
    handles+=[Line2D([],[],marker='o',lw=0,color=GRAY,label='Clutter'),Line2D([],[],color='k',label='Predicted group'),Line2D([],[],lw=0,marker='x',color='crimson',label='Wrong car')]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.078,.988-.46/fig.get_figheight()),ncol=6,frameon=False)
    for v,a in enumerate(axs):
        keep=info['view']==v
        for group in groups:
            ix=np.flatnonzero(keep&(p==group));ix=ix[np.argsort(time[ix],kind='stable')]
            a.plot(time[ix],z[ix],c=group_color(group),lw=1.7,alpha=.82,zorder=1)
        a.scatter(time[keep],z[keep],c=colors[keep],s=26,edgecolors='white',linewidths=.4,zorder=2)
        bad=keep&wrong
        a.scatter(time[bad],z[bad],c='crimson',marker='x',s=85,linewidths=1.6,zorder=3)
        a.set(ylabel='Raw z',xlim=(-.5,50.5));a.set_title(f'Sensor {v+1}',loc='left',weight='bold');a.grid(alpha=.15)
    axs[-1].set_xlabel('Elapsed time (s)')
    fig.text(.09,.012,'Dot color = true car. Line color = predicted group’s majority car. Unassigned reports have no connecting line.',fontsize=11)
    fig.savefig(out.with_name(out.stem+'_measurements.png'),dpi=150,bbox_inches='tight');plt.close(fig)
    tracks=grid_states(b,noise,p,GRID,MOTION)
    oracle_labs=np.where(y.numpy()==12,-1,y.numpy())
    correct=grid_states(b,noise,oracle_labs,GRID,MOTION)
    fig,axs=plt.subplots(1,3,figsize=(16,6.1),sharex=True,sharey=True)
    for c in range(states.shape[1]):
        truth=states[:,c,:2]
        axs[0].plot(*truth.T,'--',lw=3.5,c=COLORS[c],label=f'Car {c+1}')
        for a in axs[1:]:a.plot(*truth.T,'--',lw=3,c=COLORS[c],alpha=.68)
        curve=correct[int(y[src==c][0])][1]
        axs[1].plot(*curve.T,c='#181818',lw=1.35)
        axs[0].annotate(str(c+1),truth[-1],xytext=(4,2),textcoords='offset points',c=COLORS[c],weight='bold',fontsize=14)
    for g in groups:axs[2].plot(*tracks[g][1].T,c='#181818',lw=1.35)
    for i in np.flatnonzero(wrong|clutter):
        xy=tracks[p[i]][1][round(time[i]/.25)]
        if wrong[i]:
            actual=states[round(time[i]/.25),src[i],:2]
            axs[2].plot([actual[0],xy[0]],[actual[1],xy[1]],ls=':',lw=1.6,c='crimson',zorder=3)
            axs[2].scatter(*actual,facecolors='white',edgecolors=COLORS[src[i]],s=48,lw=1.9,zorder=4)
        axs[2].scatter(*xy,marker='x' if wrong[i] else '+',s=75,color='crimson' if wrong[i] else '#88469a',zorder=5)
    for a,title in zip(axs,['1   Simulated truth','2   RTS with correct assignments','3   RTS with model assignments']):
        a.set_title(title,loc='left',fontsize=14,weight='bold');a.set_aspect('equal',adjustable='box');a.grid(alpha=.16);a.set_xlabel('x position')
    axs[0].set_ylabel('y position')
    handles=[Line2D([],[],c=c,ls='--',lw=3,label=f'Truth · car {i+1}') for i,c in enumerate(COLORS[:states.shape[1]])]
    handles.extend([Line2D([],[],c='black',label='RTS estimate'),Line2D([],[],marker='x',ls='',c='crimson',label='Report assigned to wrong car'),Line2D([],[],marker='+',ls='',c='#88469a',label='Clutter admitted')])
    if wrong.any():
        fig.text(.51,.135,'Dotted red segment joins the wrong assignment (×) to the true car at that instant (open circle).',ha='center',fontsize=11)
    fig.suptitle('Where the cars actually drove',fontsize=20,weight='bold')
    fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=[0,.14,1,.92]);fig.savefig(out,dpi=150,bbox_inches='tight');plt.close(fig)
    oracle=apply(b,noise,oracle_labs,return_rts=True,motion=MOTION)
    stat=metrics(data,p,oracle)
    totals,by_sensor=rates(data)
    return dict(seed=seed,stats=stat,rate_totals=totals,rates=by_sensor,events=diagnose(data,p,dest,wrong),
                pd=info['pd'],offer_hz=info['offer_hz'],source_gaps=info['source_gaps'])
