import unittest
import torch

from train_moderate_repair import objective


class ClutterPrecision(unittest.TestCase):
    def test_loss_only_pushes_correct_clutter_toward_retention(self):
        k = 2
        scores = torch.tensor([[.9,.2,.1],[.5,.2,.0],[.1,.9,.0],[.7,.2,.0]],requires_grad=True)
        prior = torch.tensor([2,2,1,2])
        truth = torch.tensor([2,0,1,2])
        affinity = torch.zeros((4,4))
        passes = [(scores,affinity,prior,None)]*2
        delta = objective(passes,truth,k,True) - objective(passes,truth,k,False)
        (g,) = torch.autograd.grad(delta,scores)
        self.assertGreater(float(delta.detach()),0.)
        torch.testing.assert_close(g[[1,2]], torch.zeros((2,3)), rtol=0., atol=1e-7)
        self.assertTrue(bool((g[[0,3],2]<0.).all()))
        self.assertTrue(bool((g[[0,3],0]>0.).all()))

    def test_no_clutter_scene_is_identical(self):
        k = 2
        prior = truth = torch.tensor([0,1,1])
        scores = torch.randn((3,3))
        passes = [(scores,torch.zeros((3,3)),prior,None)]*2
        self.assertEqual(objective(passes,truth,k,True),objective(passes,truth,k,False))


if __name__ == '__main__':
    unittest.main()
