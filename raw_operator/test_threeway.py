import unittest
import numpy as np
import torch
from threeway_scene import scene,clutter_shift
from scored_iteration import ScoredPass,score,roll,loss
from scipy.stats import norm
from fit_evidence import marginal_covariance
from maneuver import MOTION


class ThreewayTests(unittest.TestCase):
    def test_exact_budget_and_identity(self):
        for n in range(4):
            lo=scene(200+n,.10);hi=scene(200+n,.15)
            for a,b in zip(lo[1],hi[1]):torch.testing.assert_close(a,b)
            for d,rate in ((lo,.10),(hi,.15)):
                y=d[3].numpy();h=d[2].numpy();truth=d[4];ch=d[-1]['changes']
                self.assertEqual(len(ch),round(rate*(truth>=0).sum()))
                np.testing.assert_array_equal(sorted(v['index'] for v in ch),np.flatnonzero(y!=h))
                if n>=2:self.assertEqual({v['kind'] for v in ch},{'plant','wrong','omit'})
                for v in ch:
                    i=v['index'];self.assertEqual(y[i],v['label_before']);self.assertEqual(h[i],v['label_after'])
                    if v['kind']=='plant':self.assertTrue(truth[i]<0 and h[i]!=12)
                    if v['kind']=='wrong':self.assertTrue(truth[i]>=0 and h[i]!=12 and h[i]!=y[i])
                    if v['kind']=='omit':self.assertTrue(truth[i]>=0 and h[i]==12)
                self.assertFalse(d[-1]['source_gaps'])
    def test_reference_and_unassigned_support(self):
        d=scene(211,.10);h=np.where(d[2].numpy()==12,-1,d[2].numpy());z=d[0][0];j=z.J[0]
        v=j@marginal_covariance(MOTION,z.time)[:4,:4]@j+.018**2
        expected=np.log(norm.pdf(z.z[0])/(.5*norm.pdf(z.z[0])+.5*norm.pdf(z.z[0],scale=np.sqrt(v))))
        self.assertAlmostEqual(expected,clutter_shift([z])[0])
        a=score(d[0],d[6],h);b=score(d[0],d[6],h,clutter_shift=d[-1]['clutter_shift'])
        np.testing.assert_allclose(b.llr-a.llr,np.where(a.supported,d[-1]['clutter_shift'][:,None],0.),atol=1e-9)
        self.assertFalse(b.current_supported[h<0].any());self.assertFalse(b.current[h<0].any())
    def test_presence_initialization_and_actual_training(self):
        d=scene(215,.10);base=ScoredPass(contrast=True,recurrent=True)
        m=ScoredPass(contrast=True,recurrent=True,report_presence=True)
        m.load_state_dict(base.state_dict(),strict=False)
        _,_,a=roll(base,d,1);ps,ev,b=roll(m,d,2)
        torch.testing.assert_close(a[0].exp(),b[0].exp(),rtol=1e-4,atol=1e-6)
        sum(loss(q,d[3]) for q in b).backward()
        self.assertTrue(torch.isfinite(m.presence_head.read[-1].weight.grad).all())
        self.assertGreater(m.presence_head.read[-1].weight.grad.norm().item(),0)
        np.testing.assert_allclose(ev[-1].current,score(d[0],d[6],ps[-1],clutter_shift=d[-1]['clutter_shift']).current)
