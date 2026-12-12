"""Online sparse road simulator and batch partition helpers."""
from dataclasses import dataclass
import numpy as np

TIME_SCALE = 16.
FRAGMENT_GAP = 30.
NOISE = .010


@dataclass
class Batch:
    t: np.ndarray
    s: np.ndarray
    J: np.ndarray
    z: np.ndarray
    sigma: np.ndarray

    def __len__(self):
        return len(self.t)

    def take(self, i):
        return Batch(self.t[i],self.s[i],self.J[i],self.z[i],self.sigma[i])


def rounded_loop(corners, r=.15):
    """Sample a closed road centreline with curved intersection turns."""
    path = []
    u = np.linspace(0,1,24)[:,None]
    for i,p in enumerate(corners):
        d1 = corners[i-1]-p
        d2 = corners[(i+1)%4]-p
        a = p+r*d1/np.linalg.norm(d1)
        b = p+r*d2/np.linalg.norm(d2)
        path.extend((1-u)**2*a+2*u*(1-u)*p+u*u*b)
    path = np.array(path)
    return np.r_[path,path[:1]]


def road_states(rng,count,heldout,duration):
    """Returns continuous-time truth sampled every 0.025 time units."""
    t = np.linspace(0,duration,max(3,int(duration/.35)+1))
    tau=t/TIME_SCALE
    states = []
    paths = []
    theta = .18 if heldout else -.12
    rot = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    for k in range(count):
        lo = rng.integers(-2,1,2)*.65
        hi = lo+rng.integers(1,3,2)*.65
        corners = np.array([lo,[hi[0],lo[1]],hi,[lo[0],hi[1]]])
        if rng.random()<.5:
            corners = corners[::-1]
        xy = rounded_loop(corners,rng.uniform(.10,.22))@rot.T
        dist = np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        cruise = rng.uniform(.20,.43)
        # Independent, smoothly correlated throttle variations, even on straight roads.
        grid=np.arange(-2.,tau[-1]+3.,rng.uniform(.52,1.22))
        dr=rng.normal(0,.24,len(grid))
        ind=np.clip(np.searchsorted(grid,tau)-1,0,len(grid)-2)
        alpha=(tau-grid[ind])/(grid[ind+1]-grid[ind])
        alpha=alpha**2*(3.-2.*alpha)
        throttle=dr[ind]*(1-alpha)+dr[ind+1]*alpha
        cyc=.18*np.sin(tau*rng.uniform(.22,.82)+rng.uniform(0,6.28))
        speed=cruise*np.clip(1+throttle+cyc,.28,1.65)
        for stop in rng.uniform(0,tau[-1],rng.poisson(tau[-1]/16)):
            duration = rng.uniform(.22,.75)
            speed *= np.clip((np.abs(tau-stop)-duration)/.46,0,1)
        traveled = (rng.uniform(0,dist[-1])+np.r_[0,np.cumsum(
                   .5*(speed[1:]+speed[:-1])*np.diff(tau))]) % dist[-1]
        pos = np.column_stack([np.interp(traveled,dist,xy[:,c]) for c in range(2)])
        vel = np.gradient(pos,t,axis=0)
        paths.append(xy)
        states.append(np.c_[pos,vel])
    return t,np.array(states),paths


def simulate(seed,size,heldout=False,stress=False,parallel=False,noise=NOISE,noisy_sensors=False, motion=None, gap_stretch=1.):
    # Size changes the recording duration, never the sensor/report rates.
    rng=np.random.default_rng(seed)
    n=int(rng.integers(4,11)); m=int(rng.integers(4,8))
    detection=rng.uniform(.55,.90,m)
    rates=rng.uniform(.23,.43,n)*(6/m)
    slow=rng.random(n)<.20
    rates[slow]*=.58
    duration=max(120.,1.40*size/(sum(rates)*sum(detection)*.65+.145*n))
    J=np.zeros((m,2,4))
    # Keep the prior benchmark's other sensor angles and random draws.
    rotation=.45 if heldout else 0.
    angles=np.r_[rotation, [rotation+i*np.pi/(m-1)+rng.uniform(-.14,.14)
                             for i in range(1,m)]]
    if parallel:
        angles[:]=rotation
    u=np.column_stack((np.cos(angles),np.sin(angles)))
    J[:,0,:2]=u
    J[:,1,2:]=u
    for attempt in range(6):
        events=[]
        for k,rate in enumerate(rates):
            # Shared on/off emission schedule, then independent reception.
            start=-rng.uniform(0,90)
            while start<duration:
                end=start+rng.uniform(24,115)
                left=max(0,start); right=min(duration,end)
                if left<right:
                    emitted=rng.uniform(left,right,rng.poisson((right-left)*rate))
                    for i,pd in enumerate(detection):
                        seen=emitted[rng.random(len(emitted))<pd]
                        seen=seen+rng.normal(0,.025,len(seen))
                        events.extend((float(t),i,k,False) for t in seen if 0<=t<=duration)
                        if stress:
                            for t in seen[rng.random(len(seen))<.13]:
                                if 0<=t<=duration:
                                    events.append((float(t),i,k,True))
                start=end+rng.uniform(16,76 if stress else 61)*gap_stretch
        for i in range(m):
            tt=rng.uniform(0,duration,rng.poisson(duration*.145*n/m))
            events.extend((float(t),i,-1,False) for t in tt)
        if len(events)>=size:
            break
        duration*=1.34
    else:
        raise RuntimeError("not enough observation events")
    # Take a chronological prefix, not an oversampled/thinned subset.
    # Preserve same-time ordering of true/ghost pairs through tie shuffling.
    event_order=rng.permutation(len(events))
    events=sorted((events[i] for i in event_order),key=lambda q:q[0])[:size]
    duration=max(events[-1][0],1.)
    trajectory = road_states if motion is None else motion
    tt,states,paths=trajectory(np.random.default_rng(seed+55000),n,heldout,duration)
    order=rng.permutation(size)
    times,s,orig,ghost=map(np.array,zip(*(events[i] for i in order)))
    z=np.empty((size,2))
    levels=np.full(m,float(noise))
    if noisy_sensors:
        nr=np.random.default_rng(seed+720000)
        idx=nr.choice(m,max(1,m//3),replace=False)
        levels[idx]*=nr.uniform(2.4,4.0,len(idx))
    sigma=np.stack((levels[s],levels[s]/TIME_SCALE),axis=-1)
    for i in range(m):
        mask=(s==i)&(orig<0)
        z[mask]=rng.uniform([-2.,-.55/TIME_SCALE],
                            [2.,.55/TIME_SCALE],(mask.sum(),2))
        scale=np.array([levels[i],levels[i]/TIME_SCALE])
        for k in range(n):
            mask=(s==i)&(orig==k)
            x=np.column_stack([np.interp(times[mask],tt,states[k,:,c]) for c in range(4)])
            z[mask]=x@J[i].T+rng.normal(0,scale,(mask.sum(),2))
        mask=(s==i)&ghost
        z[mask]+=rng.normal([.18,-.10/TIME_SCALE],
                            [.025,.025/TIME_SCALE],(mask.sum(),2))
    return Batch(times,s,J[s],z,sigma),np.where(ghost,-1,orig),(tt,states,paths)


def gap_labels(t,y,cut=FRAGMENT_GAP):
    out=np.full(len(y),-1)
    next_id=0
    for k in np.unique(y[y>=0]):
        ids=np.where(y==k)[0]
        ids=ids[np.argsort(t[ids])]
        jumps=np.cumsum(np.r_[0,np.diff(t[ids])>cut])
        out[ids]=next_id+jumps
        next_id+=1+jumps[-1]
    return out


def counts(y,p):
    """O(n) storage, no global pair matrix; count all pairs via contingencies."""
    choose=lambda k: int(np.sum(k*(k-1)//2))
    a=choose(np.unique(y[y>=0],return_counts=True)[1])
    b=choose(np.unique(p[p>=0],return_counts=True)[1])
    valid=(y>=0)&(p>=0)
    tp=choose(np.unique(np.column_stack((y[valid],p[valid])),axis=0,return_counts=True)[1])
    return np.array([tp,b-tp,a-tp,np.sum((y<0)&(p<0)),np.sum((y>=0)&(p<0)),
                     np.sum((y<0)&(p>=0))])


def metrics(c):
    def stat(tp,fp,fn):
        return {'f1':float(2*tp/max(2*tp+fp+fn,1)),'precision':float(tp/max(tp+fp,1)),
                'recall':float(tp/max(tp+fn,1))}
    return {'pair':stat(*c[:3]),'clutter':stat(*c[3:])}


