import unittest
from pathlib import Path
import numpy as np
import torch
from core import RawAssociator,pack
from relation import RelationPartition
from simulator import generate
from temporal_query import TemporalRelation

class TestTemporalQuery(unittest.TestCase):
    def test_preserves_baseline_at_initialization(self):
        base=RelationPartition().eval()
        model=TemporalRelation().eval()
        lost=model.load_state_dict(base.state_dict(),strict=False)
        self.assertEqual(set(lost.missing_keys),{'temporal_key.weight','temporal_slot.weight','temporal_slot.bias'})
        b,*_=generate(410010,215,moving=True)
        inp=pack(b)
        with torch.no_grad():torch.testing.assert_close(base(*inp),model(*inp),rtol=0,atol=0)

    def test_raw_entry_point_unsorted_variable_rows(self):
        model=TemporalRelation().eval()
        # Exercise time-conditioning rather than just its zero-init case.
        torch.manual_seed(2)
        model.temporal_slot.weight.data.normal_(0,.015)
        model.temporal_slot.bias.data.normal_(0,.015)
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            p=Path(d)/'temporal.pt'
            torch.save(dict(variant='temporal_query',model=model.state_dict()),p)
            assoc=RawAssociator(p)
            rows,*_=generate(410011,280,moving=True)
            sc=np.random.default_rng(78).permutation(len(rows))
            base=assoc(rows)
            np.testing.assert_array_equal(assoc([rows[j] for j in sc]),base[sc])
            self.assertEqual(assoc([]).shape,(0,))

    def test_conditioning_learns_from_full_partition_loss(self):
        model=TemporalRelation()
        b,*_=generate(410013,180)
        model(*pack(b)).square().mean().backward()
        self.assertGreater(float(model.temporal_slot.weight.grad.abs().sum()),0.)

    def test_expected_pairs_match_pairwise_enumeration(self):
        from train_temporal import expected_pair_counts
        p=torch.tensor([[.7,.2],[.4,.4],[.2,.4],[.1,.75],[.1,.1]])
        y=np.array([5,5,8,8,-1])
        a,b,c=expected_pair_counts(p,y)
        brute=[(i,j,float(p[i]@p[j])) for i in range(len(y)) for j in range(i)]
        self.assertAlmostEqual(float(a),sum(v for i,j,v in brute if y[i]>=0 and y[i]==y[j]),places=5)
        self.assertAlmostEqual(float(b),sum(v for i,j,v in brute),places=5)
        self.assertEqual(float(c),2.)

    def test_sustained_runs_cannot_cross_changed_track_id(self):
        from check_holistic import identity_diagnostics
        a=np.array([0,0,0,0,0,1,1,1,1,1])
        t=np.arange(len(a),dtype=float)
        truth=np.zeros_like(a)
        good=np.ones_like(a,dtype=bool)
        self.assertEqual(identity_diagnostics(a,truth,truth,t,good,good),(0,10))
        pred=a.copy();pred[2]=1
        self.assertEqual(identity_diagnostics(pred,truth,truth,t,good,good),(0,5))
        src=truth.copy();src[-1]=1
        self.assertEqual(identity_diagnostics(a,src,truth,t,good,good),(1,10))

    def test_longer_gap_intervention(self):
        def gaps(factor):
            b,y,src,*_=generate(415031,9000,motion='map_free',moving=True,gap_stretch=factor)
            t=np.array([r.time for r in b])
            g=np.concatenate([np.diff(np.sort(t[src==k])) for k in np.unique(src[src>=0])])
            return np.median(g[g>30]),len(b),len(np.unique(y[y>=0]))
        a,n,k=gaps(1.);b,m,j=gaps(2.2)
        self.assertEqual(n,m)
        self.assertGreater(b,a*1.5)
        self.assertGreater(min(k,j),0)

if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
