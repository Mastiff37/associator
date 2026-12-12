import unittest
import torch

from batch_anchor import (BatchAnchor, SplitAffinityBatchAnchor, STREAM, AFFINITY_STREAM,
                          DEV, FINAL, AFFINITY_DEV, AFFINITY_FINAL, supervised)
from stage10 import attribution, stage_case


class BatchAnchorTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        _,self.raw,self.previous,self.truth = stage_case(STREAM+7,wrong_tracks=True)
        self.model = BatchAnchor().eval()

    def test_label_and_report_permutation(self):
        n = len(self.truth)
        order = torch.randperm(n)
        names = torch.cat((torch.randperm(12),torch.tensor([12])))
        logits,activation,edges = self.model(self.raw,self.previous)
        shuffled = tuple(v[order] for v in self.raw)
        a,b,c = self.model(shuffled,names[self.previous[order]])
        columns = torch.cat((order,torch.tensor([n])))
        torch.testing.assert_close(a,logits[order][:,columns])
        torch.testing.assert_close(b,activation[order])
        torch.testing.assert_close(c,edges[order][:,order])
        torch.testing.assert_close(supervised((a,b,c),names[self.truth[order]]),
                                   supervised((logits,activation,edges),self.truth))

    def test_raw_affinity_independent_of_labels_and_decoder_gradient(self):
        model = SplitAffinityBatchAnchor().eval()
        n = len(self.truth)
        shuffled = self.previous[torch.randperm(n)]
        logits,_,raw_edges = model(self.raw,self.previous)
        changed_logits,_,changed_edges = model(self.raw,shuffled)
        torch.testing.assert_close(raw_edges,changed_edges,rtol=0,atol=0)
        self.assertGreater((logits-changed_logits).abs().max().item(),0.)
        logits.square().mean().backward()
        self.assertIsNone(next(model.embed.parameters()).grad)
        self.assertIsNotNone(model.layers[-1].qkv.weight.grad)
        model.zero_grad(set_to_none=True)
        supervised(model(self.raw,self.previous),self.truth).backward()
        self.assertGreater(model.layers[0].qkv.weight.grad.abs().sum().item(),0.)

    def test_comparison_weights_and_scene_banks(self):
        torch.manual_seed(1981)
        a = SplitAffinityBatchAnchor().state_dict()
        torch.manual_seed(1981)
        b = SplitAffinityBatchAnchor(seeded_affinity=True).state_dict()
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        banks = [range(STREAM+1,STREAM+24001), range(AFFINITY_STREAM+1,AFFINITY_STREAM+24001)]
        banks += [range(base,base+96) for base in (DEV,FINAL,AFFINITY_DEV,*AFFINITY_FINAL.values())]
        self.assertEqual(sum(map(len,banks)),len(set().union(*banks)))

    def test_all_unassigned_no_count_and_dynamic_attribution(self):
        logits,act,edges = self.model(self.raw,torch.full_like(self.previous,12))
        n = len(self.previous)
        self.assertEqual(logits.shape,(n,n+1))
        loss=supervised((logits,act,edges),self.truth)
        loss.backward()
        self.assertTrue(torch.isfinite(self.model.layers[0].qkv.weight.grad).all())
        result,_,_=attribution(torch.tensor([13,13,-1,39]).numpy(),
                                torch.tensor([0,0,12,2]).numpy(),12,pred_clutter=-1)
        self.assertEqual(result.tolist(),[0,0,-1,2])


if __name__=='__main__':unittest.main()
