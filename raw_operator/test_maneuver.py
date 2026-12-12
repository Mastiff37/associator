import unittest
import numpy as np
import torch
from audit_rts import grid_states
from core import pack
from kalman import apply
from maneuver import MOTION, GRID, scene
from maneuver_model import ManeuverReadout
from matched_motion import oracle_filter
from batch_trajectory import objective


class ManeuverTests(unittest.TestCase):
    def test_generator_labels_and_irregular_observations(self):
        b,_,h,y,src,states,r=scene(16000003)
        clean=scene(16000003,clean=True)
        self.assertEqual(int((h!=y).sum()),round(.1*int((y!=12).sum())))
        self.assertGreater(int(((h!=y)&(h!=12)).sum()),0)
        self.assertGreater(int(((h!=y)&(h==12)).sum()),0)
        self.assertTrue(torch.equal(clean[3],y))
        self.assertTrue(torch.equal(clean[2],y))
        self.assertEqual({len(z.z) for z in b},{1,2})
        for a,c in zip(b,clean[0]):
            np.testing.assert_array_equal(a.z,c.z);np.testing.assert_array_equal(a.J,c.J)
        self.assertEqual(states.shape,(201,3,6))

    def test_derivative_and_permutation(self):
        b,x,h,y,*_=scene(16000003)
        m=ManeuverReadout();t=x[0];span=t.max();u=(2*t/span-1)[:,None]
        op=m.time_features(t,u)
        eps=.002
        num=(m.time_features(t,u+2*eps/span)-m.time_features(t,u-2*eps/span))/(2*eps)
        torch.testing.assert_close(num[:,:2],op[:,2:],atol=.0001,rtol=.01)
        out=m(x,h);ix=torch.randperm(len(t))
        sh=m(tuple(a[ix] for a in x),h[ix])
        torch.testing.assert_close(out[0][ix],sh[0],atol=.0005,rtol=.001)
        objective(out,y).backward();self.assertTrue(torch.isfinite(m.log_frequency.grad).all())

    def test_matched_filter_and_grid_consistency(self):
        b,_,h,y,src,states,r=scene(16000003)
        idx=sorted(np.flatnonzero(src==0),key=lambda i:b[i].time)
        reports=[b[i] for i in idx];noise=[r[i] for i in idx];labels=np.zeros(len(idx),int)
        track=[(z.time,z.z,z.J,np.diag(sd**2),None) for z,sd in zip(reports,noise)]
        f,_,_,s=apply(reports,noise,labels,motion=MOTION,return_rts=True)
        ref=np.array([v[0] for v in oracle_filter(track,motion=MOTION)])
        np.testing.assert_allclose(f,ref,atol=1e-9)
        _,g=grid_states(reports,noise,labels,GRID,MOTION)[0]
        times=[round(z.time/.25) for z in reports]
        np.testing.assert_allclose(g[times],s[:,:2],atol=1e-8)

    def test_rival_frozen_experts_and_matched_utility(self):
        from maneuver_model import RivalReadout
        m=RivalReadout();_,x,h,y,*_=scene(16000003)
        out=m(x,h)
        torch.testing.assert_close(out[0],m.moving(x,h)[0])
        names=torch.cat((torch.randperm(12),torch.tensor([12])))
        a=objective(out,y,wrong_identity_cost=.5)
        b=objective(m(x,names[h]),names[names[y]],wrong_identity_cost=.5)
        torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-4)
        a.backward()
        self.assertGreater(m.out.weight.grad.norm().item(),0)
        self.assertIsNone(m.moving.curve.weight.grad)
