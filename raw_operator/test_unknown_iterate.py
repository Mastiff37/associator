import unittest
import numpy as np
import torch
from core import pack, Report
from unknown_iterate import Iterate, variable_scene, target_loss
from fit_evidence import predictive_llr

class UnknownGate(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(28)
    def test_all_clutter_explicit_and_implicit_match(self):
        b,y,_=variable_scene(476000,2)
        x=pack(b)
        m=Iterate(capacity=8).eval()
        p=m(*x)
        q=m(*x,torch.full((len(b),),8,dtype=torch.long))
        for (a,_),(z,_) in zip(p,q):
            torch.testing.assert_close(a,z)
        self.assertEqual(p[-1][0].shape,(len(b),9))
    def test_fit_hook_sees_current_partition_each_time(self):
        b,_,_=variable_scene(476017,2)
        m=Iterate().eval()
        seen=[]
        def score(logits,assignment):
            seen.append(assignment.clone())
            return logits
        q=m(*pack(b),fit_adjust=score)
        self.assertTrue((seen[0]==m.capacity).all())
        for a,(p,_) in zip(seen[1:],q):
            torch.testing.assert_close(a,p.argmax(1))

    def test_zero_and_variable_counts_backprop(self):
        m=Iterate(capacity=8)
        for count in range(4):
            b,y,_=variable_scene(508010,count)
            self.assertEqual(len(np.unique(y[y>=0])),count)
            a=m(*pack(b))
            loss=sum(target_loss(p,o,y) for p,o in a)
            m.zero_grad(set_to_none=True)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(m.birth.in_proj_weight.grad.abs().sum().item(),0)
    def test_score_is_missing_without_history_and_no_self_fit(self):
        b,y,_=variable_scene(508022,1)
        no=[np.array([.004]) for _ in b]
        _,missing=predictive_llr(b,no,np.full(len(b),-1),3)
        self.assertFalse(missing.any())
        a,ok=predictive_llr(b,no,y,3)
        self.assertTrue(ok[:,0].any()); self.assertFalse(ok[:,1:].any())
        i=np.flatnonzero(ok[:,0] & (y==0))[8]
        h=y.copy();h[i]=-1
        new,new_ok=predictive_llr(b,no,h,3)
        self.assertTrue(new_ok[i,0])
        self.assertAlmostEqual(a[i,0],new[i,0])
        noisy=list(b)
        noisy[i]=Report(b[i].time,b[i].z+2,b[i].J)
        z,_=predictive_llr(noisy,no,y,3)
        self.assertLess(z[i,0],a[i,0])

if __name__=='__main__':
    unittest.main()
