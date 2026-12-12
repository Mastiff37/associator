import unittest
from train_to_plateau import advance

class TestValidationStop(unittest.TestCase):
    def setUp(self):
        self.base=dict(coverage=.8,shared_reports=100,matched_rmse=.5,baseline_rmse=.5,
                       physical_impurity=.4,score=.2)
        self.meta=dict(best_score=.2,best_step=0,progress_score=.2,stale=0)

    def test_tiny_gains_do_not_reset_patience(self):
        ok,best,done=advance(120,dict(self.base,score=.201),self.base,self.meta)
        self.assertTrue(ok and best and not done)
        self.assertEqual(self.meta['stale'],1)
        self.assertEqual(self.meta['best_step'],120)
        advance(240,dict(self.base,score=.203),self.base,self.meta)
        self.assertEqual(self.meta['stale'],0)

    def test_coverage_or_error_regression_blocks_selection(self):
        for kwargs in (dict(coverage=.70),dict(matched_rmse=.53),dict(shared_reports=60),
                       dict(physical_impurity=.46)):
            self.assertFalse(advance(120,dict(self.base,score=.3,**kwargs),self.base,self.meta)[0])
        self.assertEqual(self.meta['best_step'],0)

    def test_minimum_budget_then_plateau(self):
        for i in range(1,10):
            self.assertFalse(advance(i*120,self.base,self.base,self.meta)[2])
        self.assertTrue(advance(1200,self.base,self.base,self.meta)[2])

if __name__=='__main__':unittest.main()
