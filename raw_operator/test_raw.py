import unittest
import numpy as np
import torch
from core import Report,RawPartition,pack
from simulator import generate,state_sample
from kalman import apply

class TestRaw(unittest.TestCase):
    def test_true_report_is_exact_mixed_operator_in_zero_noise(self):
        examples,labels,source,(tt,truth,_),sigmas=generate(378901,170,motion='map_free',noise=0.)
        self.assertGreaterEqual(len({len(r.z) for r in examples}),2)
        self.assertTrue(any(((r.J[:,:2]!=0).any(-1)&(r.J[:,2:]!=0).any(-1)).any() for r in examples))
        for r,k in zip(examples,source):
            if k>=0:
                np.testing.assert_allclose(r.z,r.J@state_sample(tt,truth[k],r.time),atol=1e-9)
    def test_report_order_and_row_order(self):
        rng=np.random.default_rng(14)
        b,*_=generate(378901,80)
        net=RawPartition().eval()
        perm=rng.permutation(len(b))
        examples=[]
        for i in perm:
            r=b[i];p=rng.permutation(len(r.z))
            examples.append(Report(r.time,r.z[p],r.J[p]))
        with torch.inference_mode():
            y=net(*pack(b));z=net(*pack(examples))
        torch.testing.assert_close(z,y[perm],atol=2e-6,rtol=1e-5)
    def test_neighborhood_order_even_with_ties(self):
        rng=np.random.default_rng(42)
        b,*_=generate(378901,119)
        z=sorted(b,key=lambda r:r.time)
        for i in range(94,99):
            z[i].time=z[94].time
        p=rng.permutation(len(z))
        net=RawPartition(neighborhood=True).eval()
        with torch.inference_mode():
            a=net(*pack(z));b1=net(*pack([z[i] for i in p]))
        torch.testing.assert_close(a[p],b1,atol=1.e-5,rtol=1.e-5)
    def test_relations_preserve_permutation_with_ties_and_ragged_rows(self):
        from relation import RelationPartition
        rng=np.random.default_rng(77142)
        b,*_=generate(378901,220)
        b=sorted(b,key=lambda r:r.time)
        for i in range(45,52):
            b[i].time=b[46].time
        p=rng.permutation(len(b))
        shuffled=[]
        for i in p:
            r=b[i]
            ix=rng.permutation(len(r.z))
            shuffled.append(Report(r.time,r.z[ix],r.J[ix]))
        net=RelationPartition().eval()
        with torch.inference_mode():
            a=net(*pack(b))
            c=net(*pack(shuffled))
        torch.testing.assert_close(a[p],c,atol=2e-5,rtol=2e-5)

    def test_more_rows_than_training_simulator(self):
        z=np.arange(9,dtype=float)
        j=np.arange(36,dtype=float).reshape(9,4)
        net=RawPartition().eval()
        with torch.inference_mode():
            out=net(*pack([Report(0,z,j),Report(1,z[:1],j[:1])]))
        self.assertEqual(out.shape[0],2)
        self.assertTrue(torch.isfinite(out).all())
    def test_absolute_time_precision(self):
        r=[Report(2.e9,x*np.ones(1),np.ones((1,4))) for x in (0,1)]
        r[1].time+=.043
        self.assertAlmostEqual(float(pack(r)[0][1]),.043,places=5)
    def test_masked_prediction_cannot_see_held_out_values(self):
        from masked_operator import MaskedOperator
        b,*_=generate(378901,45)
        t,raw,valid=pack(b)
        altered=raw.clone();altered[2,:,0]+=1000
        net=MaskedOperator().eval()
        ii=torch.tensor([2]);ctx=torch.tensor([[1,3,4,5]]);seen=torch.ones_like(ctx,dtype=torch.bool)
        with torch.inference_mode():
            a=net(t,net.embed(t,raw,valid),ii,ctx,seen,raw)
            c=net(t,net.embed(t,altered,valid),ii,ctx,seen,altered)
        torch.testing.assert_close(a,c,atol=1e-6,rtol=1e-6)

    def test_masked_support_accepts_differentiable_slot_weights(self):
        from masked_operator import MaskedOperator
        b,*_=generate(378901,33)
        t,raw,valid=pack(b)
        net=MaskedOperator().eval()
        ii=torch.tensor([2]);ctx=torch.tensor([[1,3,4,5]])
        seen=torch.ones_like(ctx,dtype=torch.bool)
        logits=torch.tensor([[.1,.7,-.3,-.4]],requires_grad=True)
        h=net.embed(t,raw,valid)
        out=net(t,h,ii,ctx,seen,raw,logits.sigmoid())
        out.square().sum().backward()
        self.assertGreater(float(logits.grad.abs().sum()),1.e-7)
        same=net(t,h,ii,ctx,seen,raw,torch.ones_like(logits))
        torch.testing.assert_close(same,net(t,h,ii,ctx,seen,raw),atol=1e-6,rtol=1e-6)

    def test_generic_oracle_support(self):
        b,y,_,_,s=generate(391144,450,motion='map_free',heterogeneous=True)
        x,ok,jump=apply(b,s,y)
        self.assertGreater(ok.sum(),200)
        self.assertTrue(np.isfinite(x[ok]).all())

if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
