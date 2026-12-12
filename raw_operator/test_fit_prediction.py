import unittest

import numpy as np
import torch

from core import Report, pack
from fit_history import ReverseEvidenceRepair
from fit_prediction import PredictionRepair, prediction_loss, raw_assignment_loss, history_trust_loss
from moderate_repair_cases import moderate_case
from repair_rescored import loop


class HeldOutPrediction(unittest.TestCase):
    def test_report_cannot_predict_itself(self):
        torch.set_num_threads(2)
        rng=np.random.default_rng(561)
        reports=[Report(float(i),rng.normal(size=m),rng.normal(size=(m,4)))
                 for i,m in enumerate([1,2,1,3,1,2])]
        m=PredictionRepair()
        raw=pack(reports)
        h=torch.tensor([0,1,1,0,2,1])
        a,b,c=m.predict_rows(*raw,h,2)
        changed=list(reports)
        r=reports[3]
        changed[3]=Report(r.time,r.z+5,r.J)
        aa,bb,cc=m.predict_rows(*pack(changed),h,2)
        torch.testing.assert_close(a[3],aa[3],rtol=0,atol=0)
        torch.testing.assert_close(b[3],bb[3],rtol=0,atol=0)
        torch.testing.assert_close(c,cc)
        changed[3]=Report(r.time,-r.z,-r.J)
        cc,dd,_=m.predict_rows(*pack(changed),h,2)
        torch.testing.assert_close(a[3],-cc[3])
        torch.testing.assert_close(b[3],dd[3])

    def test_repair_initialization_and_prediction_training(self):
        torch.set_num_threads(2)
        parent=ReverseEvidenceRepair()
        m=PredictionRepair()
        m.load_state_dict(parent.state_dict(),strict=False)
        for seed in (632000,632003):
            b,raw,h,y,k=moderate_case(seed)
            pa,ph=loop(parent,b,raw,h,k)
            pr=[]
            qa,qh=loop(m,b,raw,h,k,predictions=pr)
            for p,q in zip(pa,qa):
                torch.testing.assert_close(p[0],q[0])
                np.testing.assert_array_equal(p[3],q[3])
            torch.testing.assert_close(ph,qh)
            loss=prediction_loss(pr[0],raw,y,k)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            if seed%4:
                self.assertGreater(float(m.pred_decode[-1].weight.grad.abs().sum()),0.)
            else:
                self.assertEqual(float(loss.detach()),0.)

    def test_isolated_head_sees_no_kalman_columns(self):
        torch.set_num_threads(2)
        m=PredictionRepair(isolate_raw_head=True)
        for name,p in m.named_parameters():
            p.requires_grad_(name.startswith('pred_'))
        seen=[]
        hook=m.pred_evidence.register_forward_pre_hook(lambda _,args: seen.append(args[0].detach()))
        b,raw,h,y,k=moderate_case(632003)
        pred=[]
        passes,_=loop(m,b,raw,h,k,predictions=pred)
        loss=passes[0][0].mean()+prediction_loss(pred[0],raw,y,k)
        loss.backward()
        hook.remove()
        self.assertTrue(all(torch.count_nonzero(x[...,-2:])==0 for x in seen))
        self.assertTrue(all(p.grad is None for n,p in m.named_parameters() if not n.startswith('pred_')))
        self.assertGreater(float(m.pred_evidence[-1].weight.grad.abs().sum()),0.)

    def test_contrast_supervises_unclutter_and_competitors(self):
        k=2
        logits=torch.zeros((4,3),requires_grad=True)
        has=torch.tensor([[1,1],[1,1],[1,0],[0,0]]).bool()
        target=torch.tensor([0,1,1,2]) # row 2's true slot unavailable; row 3 no tracks
        loss=raw_assignment_loss((None,None,has,logits),target,k)
        g=torch.autograd.grad(loss,logits)[0]
        self.assertLess(float(g[0,0]),0.)
        self.assertGreater(float(g[0,1]),0.)
        self.assertTrue(bool((g[2:]==0).all()))
        logits2=torch.zeros_like(logits,requires_grad=True)
        target[1]=k
        g2=torch.autograd.grad(raw_assignment_loss((None,None,has,logits2),target,k),logits2)[0]
        self.assertTrue(bool((g2[1,:2]>0).all()))

    def test_reliability_does_not_leak_held_out_z(self):
        torch.set_num_threads(2)
        b,raw,h,y,k=moderate_case(632003)
        m=PredictionRepair(isolate_raw_head=True,trust_history=True)
        idx=int(torch.where(h<k)[0][0])
        t,z,valid=raw
        changed=z.clone()
        changed[idx,:,0]+=2
        mu,scale,has=m.predict_rows(*raw,h,k)
        mu2,scale2,has2=m.predict_rows(t,changed,valid,h,k)
        torch.testing.assert_close(mu[idx],mu2[idx],atol=1e-7,rtol=1e-6)
        torch.testing.assert_close(scale[idx],scale2[idx],atol=1e-7,rtol=1e-6)
        torch.testing.assert_close(has,has2)
        pred=[]
        loop(m,b,raw,h,k,predictions=pred)
        loss=history_trust_loss(pred[0],h,y,k)+prediction_loss(pred[0],raw,y,k)
        loss.backward()
        self.assertGreater(float(m.pred_trust[-1].weight.grad.abs().sum()),0.)


if __name__=='__main__':
    unittest.main()
