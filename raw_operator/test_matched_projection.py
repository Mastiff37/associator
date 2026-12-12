import unittest

import numpy as np
from scipy.stats import norm

from audit_matched_projection import START, predict, scene
from matched_motion import Motion


class ConditionalTest(unittest.TestCase):
    def test_closed_form_and_tied_report_exclusion(self):
        t = np.array([0., 1., 1., 2.])
        cov = np.full((4,4), .5) + .5*np.eye(4)
        y = np.zeros(len(t),dtype=int)
        z = np.array([-.2,.4,.8,.9])
        logs = predict(t,z,cov,y,'both')
        # Querying report 1, only reports 0 and 3 may participate.
        mean = (z[0] + z[3])/3
        variance = 2/3
        self.assertAlmostEqual(logs[1,0],norm.logpdf(z[1],mean,variance**.5))
        changed = z.copy()
        changed[2] += 11.
        for direction in ('past','future','both'):
            np.testing.assert_array_equal(
                predict(t,changed,cov,y,direction)[1],
                predict(t,z,cov,y,direction)[1])

    def test_fixture_preserves_rank_deficiency_and_mixes_corruption(self):
        t,j,z,y,h,states,sep,_ = scene(START,Motion())
        self.assertEqual(j.shape,(len(t),6))
        np.testing.assert_array_equal(j[:,2:],0.)
        np.testing.assert_allclose(np.linalg.norm(j,axis=1),1)
        self.assertTrue(np.any((y<3)&(h==3)))
        self.assertTrue(np.any((y<3)&(h<3)&(y!=h)))
        self.assertTrue(np.isfinite(states).all())


if __name__ == '__main__':
    unittest.main()
