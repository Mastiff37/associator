import unittest

import numpy as np
import torch

from core import Report
from fit_evidence import reverse_assignment_scores
from fit_history import ShadowRepair, ReverseEvidenceRepair
from repair_curriculum import case
from repair_rescored import loop


class ReverseFit(unittest.TestCase):
    def test_strictly_future_mixed_j(self):
        reports = [Report(float(t), np.array([.1+t*.02]), np.array([[.25, .7, .33, .15]]))
                   for t in (0, 1, 2, 2, 3, 4)]
        noise = [np.array([.004]) for _ in reports]
        a = np.zeros(len(reports), dtype=int)
        ref, matrix, _ = reverse_assignment_scores(reports, noise, a, 2)
        changed = [Report(r.time, r.z + (1 if r.time <= 2 and i != 2 else 0), r.J)
                   for i,r in enumerate(reports)]
        other, _, _ = reverse_assignment_scores(changed, noise, a, 2)
        self.assertEqual(ref[2], other[2])
        changed[-1] = Report(4., np.array([1.]), reports[-1].J)
        other, _, _ = reverse_assignment_scores(changed, noise, a, 2)
        self.assertNotEqual(ref[2], other[2])
        a[2] = 2
        own, candidates,_ = reverse_assignment_scores(reports, noise, a, 2)
        self.assertEqual(own[2], 0.)
        self.assertEqual(candidates[2,0], matrix[2,0])

    def test_zero_initial_effect_and_unchanged_forward(self):
        torch.set_num_threads(2)
        parent = ShadowRepair()
        m = ReverseEvidenceRepair()
        m.load_state_dict(parent.state_dict(), strict=False)
        b,x,h,_,k = case(641003,raw=True)
        va,ha = loop(parent,b,x,h,k)
        vb,hb = loop(m,b,x,h,k)
        for a,v in zip(va,vb):
            torch.testing.assert_close(a[0],v[0])
            np.testing.assert_array_equal(a[3],v[3])
        torch.testing.assert_close(ha,hb)
        vb[0][0].sum().backward()
        self.assertGreater(float(m.reverse_track[-1].weight.grad.abs().sum()),0.)


if __name__ == '__main__':
    unittest.main()
