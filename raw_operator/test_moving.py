import unittest
import numpy as np
import torch
from simulator import generate,state_sample
from kalman import apply,reference

class TestMoving(unittest.TestCase):
    def test_intervention_is_only_operator(self):
        fixed,y0,s0,tr0,v0,sensors0=generate(405001,850,noise=0.,return_sources=True)
        move,y1,s1,tr1,v1,sensors1=generate(405001,850,noise=0.,moving=True,return_sources=True)
        np.testing.assert_array_equal(y0,y1);np.testing.assert_array_equal(s0,s1)
        for i in range(3):
            for a,b in zip(tr0[i],tr1[i]):np.testing.assert_array_equal(a,b)
        self.assertEqual(len(fixed),len(move))
        for a,b,k in zip(fixed,move,s0):
            self.assertEqual(a.time,b.time);self.assertEqual(a.J.shape,b.J.shape)
            np.testing.assert_allclose(a.J@a.J.T,b.J@b.J.T,atol=1e-12)
            if k>=0:
                x=state_sample(tr0[0],tr0[1][k],a.time)
                np.testing.assert_allclose(a.z,a.J@x,atol=1e-12)
                np.testing.assert_allclose(b.z,b.J@x,atol=1e-12)
        one=np.flatnonzero(sensors0==sensors0[0]);a,b=one[:2]
        self.assertTrue(np.array_equal(fixed[a].J,fixed[b].J))
        self.assertFalse(np.array_equal(move[a].J,move[b].J))
        np.testing.assert_array_equal(sensors0,sensors1)

    def test_true_report_noise_is_paired(self):
        fixed,y0,s0,tr0,v0=generate(405011,490,noise=.02,heterogeneous=True)
        move,y1,s1,tr1,v1=generate(405011,490,noise=.02,heterogeneous=True,moving=True)
        for a,b,k,u,v in zip(fixed,move,s0,v0,v1):
            np.testing.assert_array_equal(u,v)
            if k>=0:
                x=state_sample(tr0[0],tr0[1][k],a.time)
                np.testing.assert_allclose(a.z-a.J@x,b.z-b.J@x,atol=1e-12)

    def test_deliberately_ambiguous_fixed_operator(self):
        from operator_probe import parallel_ambiguity
        fixed,y=parallel_ambiguity()
        move,m=parallel_ambiguity(moving=True)
        for t in {q.time for q in fixed}:
            a,b=[q.z for q in fixed if q.time==t]
            np.testing.assert_array_equal(a,b)
        # At t=0 even the moving case is ambiguous; later samples separate.
        for t in {q.time for q in move if q.time>0}:
            a,b=[q.z for q in move if q.time==t]
            self.assertFalse(np.allclose(a,b))
        np.testing.assert_array_equal(y,m)

    def test_oracle_can_localize_with_moving_operators(self):
        for motion in ('road','map_free'):
            b,y,src,tr,no=generate(405006,1500,motion=motion,moving=True,heterogeneous=True)
            x,ready,_=apply(b,no,y)
            p=reference(b,src,tr)
            ok=ready&(src>=0)
            self.assertGreater(ok.sum()/(src>=0).sum(),.85)
            self.assertLess(np.mean(np.sum((x[ok,:2]-p[ok])**2,axis=1))**.5,.05)

if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
