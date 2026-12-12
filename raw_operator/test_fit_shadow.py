import unittest
import numpy as np
from core import Report
from fit_evidence import predictive_llr
from fit_shadow import one_omission


class ExactMarginal(unittest.TestCase):
    def check_reference(self, mixed):
        rng=np.random.default_rng(221)
        t=np.array([0.,.5,.5,1.,2.,3.,5.,7.])
        p=np.array([0,1,0,0,1,1,0,-1])
        rows=np.array([1,1,2,1,2,1,2,2]) if mixed else np.ones(len(t),int)
        b=[Report(float(time),rng.normal(0.,.1,r),rng.normal(size=(r,4))) for time,r in zip(t,rows)]
        no=[np.full(r,.07) for r in rows]
        a=one_omission(b,no,p,2)
        same=predictive_llr(b,no,p,2,dense=True)[0]
        for i in range(len(p)):
            for j in range(2):
                past=np.flatnonzero((p==j)&(t<t[i]))
                shadow=[]
                for q in past:
                    removed=p.copy();removed[q]=-1
                    z=predictive_llr(b,no,removed,2,dense=True)[0]
                    shadow.append(z[i,j])
                expected=same[i,j]
                if shadow:
                    expected=np.logaddexp(expected,np.logaddexp.reduce(shadow)-np.log(len(shadow)))-np.log(2.)
                self.assertAlmostEqual(a[i,j],expected,places=7)
    def test_scalar(self):
        self.check_reference(False)
    def test_mixed_rows(self):
        self.check_reference(True)

if __name__=='__main__':unittest.main()
