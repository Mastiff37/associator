"""Independent 2D semi-Markov motions, with no road network."""
from enum import IntEnum
import numpy as np


class Mode(IntEnum):
    STRAIGHT=0
    LEFT=1
    RIGHT=2
    SLOW=3


# Change mode at the end of a sampled dwell. No deterministic route or waypoints.
TRANS=np.array([[0.,.37,.37,.26],[.68,0.,.13,.19],
                [.68,.13,0.,.19],[.76,.12,.12,0.]])
MEAN_DWELL=np.array([14.,9.,9.,11.])


def simulate_motion(rng,count,heldout,duration,return_modes=False):
    if not np.isfinite(duration) or duration<0 or count<1:
        raise ValueError("require a finite nonnegative duration and at least one target")
    time=np.linspace(0.,duration,max(3,int(np.ceil(duration/.30))+1))
    dt=time[1]-time[0]
    state=np.zeros((count,len(time),4))
    labels=np.zeros((count,len(time)),dtype=np.int8)
    centers=rng.normal(0,.32,(count,2))
    p=centers+rng.normal(0,.28,(count,2))
    head=rng.uniform(-np.pi,np.pi,count)
    cruise=rng.uniform(.012,.028,count)
    dwell_scale=rng.uniform(.72,1.42,count)
    turn_scale=rng.uniform(.73,1.45,count)
    # Soft, continuously applied scene-scale steering prevents most paths
    # leaving the sensor region. It is not a lane, boundary collision or map.
    radius=rng.uniform(.62,1.05,count)
    throttle=np.zeros(count)
    omega=np.zeros(count)
    speed=cruise*rng.uniform(.52,1.18,count)
    modes=rng.choice(np.arange(4),size=count,p=[.45,.19,.19,.17]).astype(int)
    expires=np.zeros(count)
    goals=np.empty(count); yaw=np.empty(count)
    for i,t in enumerate(time):
        for j in np.flatnonzero(t>=expires):
            mode=modes[j] if not i else rng.choice(4,p=TRANS[modes[j]])
            modes[j]=mode
            mean=MEAN_DWELL[mode]*dwell_scale[j]
            if heldout:
                mean*=rng.uniform(.80,1.25)
            # Shifted Gamma dwell makes the process semi-Markov and creates
            # variation after conditioning on mode and on vehicle.
            expires[j]=t+3.+rng.gamma(2.35,(mean-3.)/2.35)
            if mode==Mode.SLOW:
                goals[j]=cruise[j]*rng.uniform(0.,.20)
                yaw[j]=rng.uniform(-.007,.007)
            elif mode==Mode.STRAIGHT:
                goals[j]=cruise[j]*rng.uniform(.81,1.16)
                yaw[j]=0.
            else:
                goals[j]=cruise[j]*rng.uniform(.59,.98)
                yaw[j]=(1 if mode==Mode.LEFT else -1)*turn_scale[j]*rng.uniform(.040,.125)
        labels[:,i]=modes
        vel=np.column_stack((np.cos(head),np.sin(head)))*speed[:,None]
        state[:,i,:]=np.concatenate((p,vel),axis=1)
        # Filter bounded commands, including a correlated throttle process,
        # rather than jumping velocity or heading at a mode change.
        throttle+=dt*(-throttle/5.)+.033*np.sqrt(dt)*rng.normal(size=count)
        target=goals*np.clip(1.+throttle,.55,1.48)
        new_speed=speed+np.clip((target-speed)/2.4,-.009,.009)*dt
        towards=centers-p
        distance=np.linalg.norm(towards,axis=1)
        inward=(np.arctan2(towards[:,1],towards[:,0])-head+np.pi)%(2*np.pi)-np.pi
        # Bounded soft reversion only as paths wander outward. The reference
        # centers are independent per target and not exposed to the model.
        pressure=.15*(1-np.exp(-np.maximum(0.,distance-radius)/.35))
        home=pressure*np.tanh(inward)
        command=np.clip(yaw+home,-.24,.24)
        new_omega=omega+dt*(command-omega)/1.20
        new_head=head+.5*dt*(omega+new_omega)
        new_vel=np.column_stack((np.cos(new_head),np.sin(new_head)))*new_speed[:,None]
        p=p+.5*dt*(vel+new_vel)
        head,omega,speed=new_head,new_omega,new_speed
    truth=(time,state,[])  # No road/map centerlines.
    return (*truth,labels) if return_modes else truth
