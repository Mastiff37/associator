import unittest
import numpy as np
import torch
from core import Report
from fit_evidence import assignment_scores
from repair_curriculum import SparseRepair,case
from repair_rescored import loop,warm

class CheckScoring(unittest.TestCase):
    def test_every_slot_score_and_zero_for_unassigned(self):
        J=np.array([[1.,0,0,0]])
        b=[Report(float(i),np.array([z]),J) for i,z in enumerate((.2,.2,.2,.2,.2,.2,.2,2.4,.2))]
        noise=[np.array([.01]) for _ in b]
        labels=np.array([0,0,0,0,0,0,0,0,-1])
        s,fit,ready=assignment_scores(b,noise,labels,2)
        self.assertTrue(np.isfinite(s).all())
        self.assertNotEqual(s[0],0.)
        self.assertFalse(ready[0,0])
        self.assertGreater(s[6],0.)
        self.assertLess(s[7],0.)
        self.assertEqual(s[8],0.)
        labels[7]=-1
        next_s,_,_=assignment_scores(b,noise,labels,2)
        self.assertEqual(next_s[7],0.)
        self.assertEqual(s[6],next_s[6])
    def test_recompute_from_actual_edits(self):
        torch.set_num_threads(2)
        b,x,h,y,k=case(510003,raw=True)
        m=SparseRepair(with_current_score=True).eval()
        warm(m)
        with torch.inference_mode():
            rows,end,final=loop(m,b,x,h,k,final_scores=True)
        torch.testing.assert_close(rows[1][2],rows[0][0].argmax(1))
        expected,*_=assignment_scores(b,[np.full(len(r.z),.004) for r in b],end.numpy(),k)
        np.testing.assert_allclose(final,expected)
        self.assertTrue((final[end.numpy()==k]==0.).all())
        np.testing.assert_allclose(rows[0][3],assignment_scores(b,[np.array([.004]) for _ in b],h.numpy(),k)[0])

if __name__=='__main__':
    unittest.main()
