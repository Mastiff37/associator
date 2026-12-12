import unittest
import torch
from repair_curriculum import SparseRepair, case, meets_quality_gate

class Curriculum(unittest.TestCase):
    def test_sparse_inputs_only(self):
        for i in range(510004,510012):
            x,y=case(i)
            self.assertLessEqual(int((x[3]!=y).sum()),4)
            self.assertEqual(set(x[3].tolist()),set(y.tolist()))
    def test_empty_scene_stays_clutter(self):
        torch.set_num_threads(2)
        x,y=case(510000)
        p,_=SparseRepair()(*x)
        self.assertTrue((p.argmax(1)==y).all())
    def test_gate_rejects_harming_correct_labels(self):
        good=dict(injected=100,fixed=85,new=5,correct_inputs=7000,
                  by_count={2:[100,85,5,7000,0]})
        self.assertTrue(meets_quality_gate(good))
        self.assertFalse(meets_quality_gate(dict(good,new=40)))
        self.assertFalse(meets_quality_gate(dict(good,fixed=79)))

if __name__=='__main__':
    unittest.main()
