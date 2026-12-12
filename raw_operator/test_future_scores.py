import unittest
import numpy as np
import torch
from core import Report
from fit_evidence import predictive_llr
from maneuver import MOTION
from scored_iteration import ScoredPass,scene,roll,score
from dataclasses import replace


class FutureTests(unittest.TestCase):
    def test_conditioning_and_entire_epoch_exclusion(self):
        rng=np.random.default_rng(7541)
        times=[6.5,1.,6.5,17.,12.25,17.,2.]
        b=[Report(t,rng.normal(size=n)*.06,rng.normal(size=(n,4))) for t,n in zip(times,[2,1,1,1,2,1,2])]
        noise=[np.full(len(r.z),.006) for r in b]
        labels=np.array([1,0,0,0,0,1,-1])
        moments={}
        scores,mask=predictive_llr(b,noise,labels,2,motion=MOTION,history_support=True,future=True,prediction_states=moments)
        t=6.5
        def covariance(s,u):
            if s>u:return covariance(u,s).T
            f,q=MOTION.transition(s);p=f@MOTION.prior()@f.T+q
            return p@MOTION.transition(u-s)[0].T
        for g in (0,1):
            ix=[i for i,r in enumerate(b) if labels[i]==g and r.time>t]
            H=[np.pad(b[i].J,((0,0),(0,2))) for i in ix]
            V=np.block([[a@covariance(b[i].time,b[j].time)@v.T for j,v in zip(ix,H)] for i,a in zip(ix,H)])
            V+=np.diag(np.concatenate([noise[i]**2 for i in ix]))
            cross=np.hstack([covariance(t,b[i].time)@h.T for h,i in zip(H,ix)])
            mean=cross@np.linalg.solve(V,np.concatenate([b[i].z for i in ix]))
            cov=covariance(t,t)-cross@np.linalg.solve(V,cross.T)
            np.testing.assert_allclose(moments[t][0][g],mean,rtol=1e-9,atol=1e-10)
            np.testing.assert_allclose(moments[t][1][g],cov,rtol=1e-9,atol=1e-10)
            j=np.pad(b[0].J,((0,0),(0,2)));v=b[0].z-j@mean;S=j@cov@j.T+np.diag(noise[0]**2)
            expected=-.5*(np.linalg.slogdet(S)[1]+v@np.linalg.solve(S,v)-b[0].z@b[0].z)
            self.assertAlmostEqual(scores[0,g],expected,places=8)
        changed=[Report(r.time,r.z+13,r.J) if r.time==t else r for r in b];new={}
        predictive_llr(changed,noise,labels,2,motion=MOTION,history_support=True,future=True,prediction_states=new)
        for old,updated in zip(moments[t],new[t]):np.testing.assert_array_equal(old,updated)
        self.assertFalse(mask[3].any());self.assertTrue(mask[0].all())
        ev=score(b,noise,labels,both=True);self.assertEqual(ev.future.current[6],0)
        self.assertFalse(ev.future.current_supported[6])

    def test_control_mask_and_endpoint_recomputation(self):
        d=scene(555);m=ScoredPass(contrast=True,recurrent=True,directional=True,use_future=False)
        torch.nn.init.normal_(m.direction[-1].weight)
        p,e,l=roll(m,d,2)
        for h,v in zip(p,e):np.testing.assert_allclose(v.future.llr,score(d[0],d[6],h,both=True).future.llr)
        changed=replace(e[0],future=replace(e[0].future,llr=e[0].future.llr+73,current=e[0].future.current+28))
        torch.testing.assert_close(l[0],m(d[1],p[0],changed),rtol=0,atol=0)
        m.use_future=True
        self.assertFalse(torch.equal(m(d[1],p[0],changed),m(d[1],p[0],e[0])))
