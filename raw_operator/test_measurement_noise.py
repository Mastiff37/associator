import unittest
import numpy as np
from audit_measurement_noise import verify_pair
from threeway_scene import scene
from core import Report
from maneuver import MOTION
from fit_evidence import predictive_llr
from audit_rts import grid_states


class MeasurementNoiseTests(unittest.TestCase):
    def test_matched_scene_intervention_and_default(self):
        seed=707
        baseline=scene(seed,.15);higher=scene(seed,.15,.006)
        self.assertGreater(verify_pair(baseline,higher)['n'],0)
        explicit=scene(seed,.15,.004)
        for a,b in zip(baseline[0],explicit[0]):np.testing.assert_array_equal(a.z,b.z)
        for sd in (float('nan'),0.,-.004):
            with self.assertRaises(ValueError):scene(seed,.15,sd)

    def test_filter_score_and_rts_use_requested_measurement_variance(self):
        # Direct joint law for two reports; use only the motion prior and positive-time F/Q.
        t1,t2=1.25,3.5
        j1=np.array([1.,.4,1.1,0.]);j2=np.array([.7,.15,.5,.1])
        h1,h2=[np.pad(j,(0,2)) for j in (j1,j2)]
        b=[Report(t1,np.array([.07]),j1[None]),Report(t2,np.array([.065]),j2[None])]
        f,q=MOTION.transition(t1);p=f@MOTION.prior()@f.T+q
        f,q=MOTION.transition(t2-t1);p2=f@p@f.T+q
        cross=p@f.T;off=h1@cross@h2
        for sd in (.004,.006):
            noise=[np.array([sd])]*2;lab=np.zeros(2,int)
            S=np.array([[h1@p@h1+sd**2,off],[off,h2@p2@h2+sd**2]])
            conditional=S[1,1]-off**2/S[0,0];mu=off/S[0,0]*.07
            llr=-.5*(np.log(conditional)+(.065-mu)**2/conditional-.065**2)
            pred,ok=predictive_llr(b,noise,lab,1,motion=MOTION,history_support=True)
            self.assertTrue(ok[1,0]);self.assertAlmostEqual(pred[1,0],llr,places=9)
            expected=np.column_stack((p@h1,cross@h2))@np.linalg.solve(S,np.array([.07,.065]))
            smooth=grid_states(b,noise,lab,np.array([t1,t2]),MOTION)[0][1]
            np.testing.assert_allclose(smooth[0],expected[:2],rtol=1e-9,atol=1e-10)
