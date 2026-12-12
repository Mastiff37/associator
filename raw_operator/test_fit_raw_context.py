import unittest
import numpy as np
import torch

from fit_history import ContextualRepair, ReverseEvidenceRepair
from moderate_repair_cases import moderate_case
from repair_rescored import loop


class RawContext(unittest.TestCase):
    def test_initialized_like_parent_and_learns(self):
        torch.set_num_threads(2)
        parent=ReverseEvidenceRepair()
        candidate=ContextualRepair()
        candidate.load_state_dict(parent.state_dict(),strict=False)
        for seed in (632000,632001,632003):
            b,raw,h,y,k=moderate_case(seed)
            pp,ph=loop(parent,b,raw,h,k)
            cp,ch=loop(candidate,b,raw,h,k)
            for p,c in zip(pp,cp):
                torch.testing.assert_close(p[0],c[0])
                np.testing.assert_array_equal(p[3],c[3])
            torch.testing.assert_close(ph,ch)
        cp[0][0].mean().backward()
        self.assertGreater(float(candidate.raw_context_tracks[-1].weight.grad.abs().sum()),0.)

    def test_permutation_equivariance_after_learning(self):
        torch.set_num_threads(2)
        m=ContextualRepair()
        with torch.no_grad():
            m.raw_context_tracks[-1].weight.normal_()
            m.raw_context_clutter[-1].weight.normal_()
        b,raw,h,y,k=moderate_case(632003)
        p=torch.arange(len(b)-1,-1,-1)
        a,ah=loop(m,b,raw,h,k)
        c,ch=loop(m,[b[i] for i in p],tuple(t[p] for t in raw),h[p],k)
        for j in range(2):
            torch.testing.assert_close(a[j][0][p],c[j][0],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(ah[p],ch)


if __name__=='__main__':
    unittest.main()
