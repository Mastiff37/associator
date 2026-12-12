import unittest
import numpy as np
import torch
from core import Report
from maneuver import MOTION
from scored_iteration import ScoredPass,score,roll,scene,loss


class ScoredIterationTests(unittest.TestCase):
    def test_first_predictions_exclude_full_report_and_all_equal_time_rows(self):
        j=np.array([[.3,.7,.2,-.1],[1.,.2,-.1,.3]])
        b=[Report(2.,np.array([.09,.18]),j),Report(4.,np.array([.11,.21]),j),Report(4.,np.array([.03]),j[:1])]
        noise=[np.full(len(r.z),.004) for r in b]
        a=score(b,noise,np.array([9,9,-1]))
        self.assertFalse(a.supported[0,0]);self.assertEqual(a.current[0],0)
        self.assertTrue(a.supported[1,0]);self.assertFalse(a.current_supported[2]);self.assertEqual(a.current[2],0)
        # Independent dense joint Gaussian conditioning on the earlier full report.
        f,q=MOTION.transition(2.);p=f@MOTION.prior()@f.T+q
        H=np.pad(j,((0,0),(0,2)));r=np.eye(2)*.004**2
        pred=H@f@p@H.T@np.linalg.solve(H@p@H.T+r,b[0].z)
        cov=H@(f@p@f.T+q)@H.T+r-(H@f@p@H.T)@np.linalg.solve(H@p@H.T+r,H@p@f.T@H.T)
        z=b[1].z;v=z-pred
        expected=-.5*(np.linalg.slogdet(cov)[1]+v@np.linalg.solve(cov,v)-z@z)
        self.assertAlmostEqual(a.current[1],expected,places=7)
        changed=[b[0],Report(4.,b[1].z+1,j),b[2]]
        self.assertEqual(score(changed,noise,np.array([9,9,-1])).llr[2,0],a.llr[2,0])

    def test_rollout_and_relabeling(self):
        d=scene(463);m=ScoredPass()
        h,e,o=roll(m,d,2)
        self.assertEqual(len(e),3)
        for p,v in zip(h,e):
            np.testing.assert_allclose(v.llr,score(d[0],d[6],p).llr)
            s=v.totals(p);self.assertEqual(s['scorable']+s['unscorable'],s['assigned'])
        inverse=np.where(h[0]>=0,206-5*h[0],-1)
        alt=m(d[1],inverse,score(d[0],d[6],inverse))
        torch.testing.assert_close(loss(o[0],d[3]),loss(alt,d[3]),rtol=.001,atol=.001)
        empty=np.full(len(h[0]),-1)
        self.assertGreater(m(d[1],empty,score(d[0],d[6],empty)).shape[1],1)
        (loss(o[0],d[3])+loss(o[1],d[3])).backward()
        self.assertTrue(torch.isfinite(m.assign.weight.grad).all())

    def test_many_to_one_tracklet_rms_and_coverage(self):
        from tracklet_rms import oracle_paths,evaluate_paths
        d=scene(465)
        ref=oracle_paths(d)
        exact=evaluate_paths(d,d[4],ref)
        self.assertEqual(exact['count'],1);self.assertEqual(exact['covered_epochs'],exact['oracle_epochs'])
        self.assertEqual(exact['tracklets'][0]['rms'],exact['tracklets'][0]['oracle_rms'])
        p=d[4].copy()
        p[(p==0)&(np.array([r.time for r in d[0]])>25)]=9
        split=evaluate_paths(d,p,ref)
        self.assertEqual([r['car'] for r in split['tracklets']],[0,0])
        self.assertEqual(split['fragments'],1)
        self.assertEqual(split['member_purity_numerator'],split['member_purity_denominator'])

    def test_contrast_control_cannot_observe_score_values(self):
        from dataclasses import replace
        d=scene(211)
        h=np.where(d[2].numpy()==12,-1,d[2].numpy())
        e=score(d[0],d[6],h)
        changed=replace(e,llr=e.llr+100,current=e.current-100,supported=~e.supported,current_supported=~e.current_supported)
        m=ScoredPass(contrast=True)
        torch.nn.init.normal_(m.contrast[-1].weight,std=.2)
        a=m(d[1],h,e,False);b=m(d[1],h,changed,False)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        empty=np.full(len(h),-1);z=m(d[1],empty,score(d[0],d[6],empty))
        loss(z,d[3],previous=empty,edit_weight=.12).backward()
        self.assertTrue(torch.isfinite(m.contrast[-1].weight.grad).all())

    def test_recurrent_model_starts_at_parent_distribution_and_trains_from_rollout(self):
        d=scene(571);h=np.where(d[2].numpy()==12,-1,d[2].numpy())
        a=ScoredPass(contrast=True);m=ScoredPass(contrast=True,recurrent=True)
        m.load_state_dict(a.state_dict(),strict=False)
        e=score(d[0],d[6],h)
        torch.testing.assert_close(a(d[1],h,e).softmax(1),m(d[1],h,e).exp(),atol=1e-5,rtol=1e-5)
        hs,ss,logits=roll(m,d,3)
        self.assertEqual(len(ss),4)
        for output in logits:torch.testing.assert_close(output.exp().sum(1),torch.ones(len(h)),atol=1e-5,rtol=1e-5)
        sum(loss(v,d[3]) for v in logits).backward()
        self.assertGreater(m.keep[-1].weight.grad.norm().item(),0)
        self.assertTrue(torch.isfinite(m.keep[-1].weight.grad).all())
