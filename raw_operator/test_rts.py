import unittest
import numpy as np

from core import Report
from kalman import apply

class RTSTest(unittest.TestCase):
    def test_same_forward_no_cross_gap_or_clutter_update(self):
        t = [0., 1., 1., 4., 6., 8., 50., 51., 52.]
        j = np.eye(4)[:2]
        reports = [Report(ti,np.array([i*.1,(-1)**i*.02]),j) for i,ti in enumerate(t)]
        noise = [np.full(2,.004) for _ in reports]
        labels = np.zeros(len(t),int)
        labels[4] = -1
        forward,ready,jump,rts = apply(reports,noise,labels,return_rts=True)
        for a,b in zip((forward,ready,jump),apply(reports,noise,labels)):
            np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(rts[[5,8]],forward[[5,8]])
        self.assertTrue(np.isnan(rts[4]).all())
        self.assertGreater(np.abs(rts[0]-forward[0]).max(),1e-4)
        changed = reports[:]
        changed[8] = Report(t[8],np.array([10.,10.]),j)
        np.testing.assert_array_equal(rts[:6],apply(changed,noise,labels,return_rts=True)[3][:6])

    def test_matches_conditioning_full_joint_gaussian(self):
        times=np.array([0.,.7,1.7,4.])
        J=[np.array([[1.,0.,0.,.05]]),np.eye(4)[1:3],
           np.array([[.5,.6,-.05,.03]]),np.eye(4)[:2]]
        reports=[Report(t,np.full(len(j),z),j) for t,j,z in zip(times,J,[.05,.12,.2,.3])]
        noise=[np.full(len(j),.009) for j in J]
        blocks=np.zeros((4,4,4,4))
        p=np.diag([2.]*2+[.04**2]*2)
        eye=np.eye(2)
        for i,dt in enumerate(np.diff(np.r_[0.,times])):
            f=np.eye(4);f[:2,2:]=dt*eye
            w=np.kron([[dt**3/3,dt**2/2],[dt**2/2,dt]],eye)*2e-5
            p=f@p@f.T+w
            blocks[i,i]=p
            if i:
                blocks[i,:i]=f@blocks[i-1,:i]
                blocks[:i,i]=np.swapaxes(blocks[i,:i],-1,-2)
        sigma=np.block([[a@blocks[i,k]@b.T for k,b in enumerate(J)] for i,a in enumerate(J)])
        sigma+=np.diag(np.concatenate(noise)**2)
        v=np.linalg.solve(sigma,np.concatenate([r.z for r in reports]))
        means=np.stack([np.hstack([blocks[i,k]@j.T for k,j in enumerate(J)])@v for i in range(4)])
        np.testing.assert_allclose(apply(reports,noise,np.zeros(4,int),return_rts=True)[3],means,atol=2e-10)

if __name__=='__main__':unittest.main()
