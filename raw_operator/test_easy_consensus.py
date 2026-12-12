import unittest
import numpy as np
import torch
from core import pack
from easy_repair import scene
from easy_consensus import Consensus


class TestConsensus(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(77)
        self.m=Consensus().eval()
        self.b,self.y,_,_=scene(464201)

    def test_unordered_reports(self):
        ids=np.random.default_rng(7).permutation(len(self.b))
        t,v,mask=pack(self.b)
        p,_=self.m(t,v,mask)
        z,_=self.m(t[ids],v[ids],mask[ids])
        torch.testing.assert_close(p[ids],z,atol=2e-5,rtol=1e-5)

    def test_sign_equivalent_scalar_reports(self):
        t,v,mask=pack(self.b)
        p,_=self.m(t,v,mask)
        signs=(1-2*(torch.arange(len(t))%2))[:,None,None]
        z,_=self.m(t,v*signs,mask)
        torch.testing.assert_close(p,z)

    def test_end_to_end_gradients(self):
        p,(a,b)=self.m(*pack(self.b))
        (p.square().mean() + a.square().mean() + b.square().mean()).backward()
        for module in (self.m.encoder,self.m.context,self.m.vote,self.m.quality):
            self.assertTrue(any(w.grad is not None and w.grad.abs().sum()>0 for w in module.parameters()))

if __name__=='__main__':
    unittest.main()
