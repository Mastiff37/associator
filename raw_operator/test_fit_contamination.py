import unittest

import numpy as np

from core import Report
from fit_evidence import assignment_scores, reverse_assignment_scores


def series():
    reports = []
    for i,t in enumerate([0,1,2,3,4,5,6,6,7,8,9,10]):
        j = np.array([[1., .05*i, .15, -.02],
                      [.07*i, 1., .02, .1]])[:1+i%2]
        x = np.array([.1+.009*t,.05-.005*t,.009,-.005])
        reports.append(Report(float(t),j@x,j))
    noise = [np.full(len(r.z),.004) for r in reports]
    return reports,noise,np.zeros(len(reports),dtype=int)


class ContaminationEvidence(unittest.TestCase):
    def test_compatibility_and_report_shape(self):
        reports,noise,assign = series()
        assign[6]=2
        for score in (assignment_scores,reverse_assignment_scores):
            for a,b in zip(score(reports,noise,assign,2),
                           score(reports,noise,assign,2,contamination=0.)):
                np.testing.assert_array_equal(a,b)
            own,matrix,ready=score(reports,noise,assign,2,contamination=.05)
            self.assertEqual(matrix.shape,(len(reports),2))
            self.assertEqual(ready.shape,matrix.shape)
            self.assertEqual(own[6],0.)
            self.assertTrue(np.isfinite(matrix).all())

    def test_tied_report_not_used_in_either_direction(self):
        reports,noise,assign = series()
        changed=reports.copy()
        r=reports[6]
        changed[6]=Report(r.time,r.z+1.,r.J)
        for score in (assignment_scores,reverse_assignment_scores):
            _,a,_=score(reports,noise,assign,2,contamination=.05)
            _,b,_=score(changed,noise,assign,2,contamination=.05)
            np.testing.assert_array_equal(a[7],b[7])
            self.assertNotEqual(a[6,0],b[6,0])

    def test_directional_uncertainty_preserves_scores_and_excludes_ties(self):
        reports, noise, assign = series()
        changed = reports.copy()
        r = reports[6]
        changed[6] = Report(r.time, r.z + 1., r.J)
        for sample in (reports, [Report(r.time, r.z[:1], r.J[:1]) for r in reports]):
            other = changed if sample is reports else [
                Report(r.time, r.z[:1], r.J[:1]) for r in changed
            ]
            obs = [s[:len(r.z)] for r, s in zip(sample, noise)]
            for score in (assignment_scores, reverse_assignment_scores):
                base = score(sample, obs, assign, 2, contamination=.05)
                extended = score(sample, obs, assign, 2, contamination=.05,
                                 return_uncertainty=True)
                contrast = score(other, obs, assign, 2, contamination=.05,
                                 return_uncertainty=True)
                for a, b in zip(base, extended[:3]):
                    np.testing.assert_array_equal(a, b)
                self.assertTrue(np.isfinite(extended[3]).all())
                np.testing.assert_array_equal(extended[3][6:8], contrast[3][6:8])

    def test_outlying_member_does_not_ruin_next_fit(self):
        reports,noise,assign = series()
        changed=reports.copy()
        r=reports[8]
        changed[8]=Report(r.time,r.z+.6,r.J)
        _,ordinary,_=assignment_scores(changed,noise,assign,2)
        own,robust,_=assignment_scores(changed,noise,assign,2,contamination=.05)
        self.assertLess(own[8],0.)
        self.assertGreater(robust[9,0],ordinary[9,0])
        self.assertGreater(robust[9,0],0.)


if __name__=='__main__':
    unittest.main()
