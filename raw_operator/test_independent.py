import unittest
import numpy as np
import torch
from sensor_scene import independent_scene,draw
from peer_model import PeerReadout
from batch_trajectory import objective


class IndependentTests(unittest.TestCase):
    def test_clocks_have_no_sensor_outages_and_visible_trials(self):
        actual=eligible=denom=0
        for seed in draw(416,8,11,32):
            b,_,h,y,c,_,_,d=independent_scene(seed)
            self.assertEqual(d['source_gaps'],[])
            self.assertEqual(d['pd'],.9)
            for v,ticks in enumerate(d['clocks']):
                self.assertLessEqual(np.diff(ticks).max()*.25,1.25)
                for car,(a,e) in enumerate(d['target_gaps']):
                    visible=(ticks*.25<a)|(ticks*.25>=e)
                    self.assertEqual(visible.sum(),d['eligible'][v,car])
                    self.assertAlmostEqual(d['active'][v,car],50-e+a)
            n=int((c>=0).sum())
            actual+=n;eligible+=d['eligible'].sum();denom+=50*d['active'].size
            bad=h!=y
            self.assertEqual(int(bad.sum()),round(.1*n))
            if seed%4>1:self.assertEqual(int((bad&(h!=12)).sum()),int(bad.sum())//2)
        self.assertAlmostEqual(actual/eligible,.9,delta=.025)
        self.assertAlmostEqual(actual/denom,1.,delta=.035)

    def test_peer_uses_only_unordered_measurements_and_provisional_membership(self):
        torch.manual_seed(42)
        _,x,h,y,*_=independent_scene(347)
        m=PeerReadout();torch.nn.init.normal_(m.peer_edge[-1].weight,std=.15)
        ix=torch.randperm(len(h))
        out=m(x,h);permuted=m(tuple(v[ix] for v in x),h[ix])
        torch.testing.assert_close(out[0][ix],permuted[0],atol=.005,rtol=.002)
        rename=torch.cat((torch.randperm(12),torch.tensor([12])))
        loss=objective(out,y);other=objective(m(x,rename[h]),rename[y])
        torch.testing.assert_close(loss,other,atol=.005,rtol=.002)
        loss.backward()
        self.assertTrue(torch.isfinite(m.log_temporal_scale.grad).all())
        self.assertIsNone(m.local.curve.weight.grad)

    def test_cross_view_is_equivariant_with_learned_correction(self):
        from cross_view_model import CrossViewReadout
        torch.manual_seed(76)
        _,x,h,y,*_=independent_scene(939)
        m=CrossViewReadout()
        torch.nn.init.normal_(m.cross_edge[-1].weight,std=.12)
        logits=m(x,h)
        idx=torch.randperm(len(h))
        changed=m(tuple(v[idx] for v in x),h[idx])
        torch.testing.assert_close(logits[0][idx],changed[0],rtol=.002,atol=.005)
        # A signed linear measurement and its joint negation describe the same observation.
        signed=(x[0],-x[1],x[2])
        torch.testing.assert_close(logits[0],m(signed,h)[0],rtol=.001,atol=.002)
        objective(logits,y).backward()
        self.assertTrue(torch.isfinite(m.kernel.grad))
        self.assertTrue(torch.isfinite(m.log_precision.grad).all())
        self.assertIsNone(m.peer_edge[-1].weight.grad)
