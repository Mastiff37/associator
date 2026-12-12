import unittest
import numpy as np
import torch
from sensor_scene import capture, draw, SPAN


class SensorTests(unittest.TestCase):
    def test_fresh_rng_namespaces_and_pair(self):
        one=draw(35,1,2,32)
        self.assertEqual(one,draw(35,1,2,32))
        self.assertFalse(set(one)&set(draw(35,2,2,32)))
        self.assertFalse(set(one)&set(draw(35,1,3,32)))
        low,high=capture(one[3])
        ix=low[-1]['master_indices']
        for i,j in enumerate(ix):
            self.assertIs(low[0][i],high[0][j])
            self.assertEqual(len(low[0][i].z),1)
        for sparse,rich in zip(low[1],high[1]):
            torch.testing.assert_close(sparse,rich[ix],rtol=0,atol=0)
        self.assertEqual(low[1][0].max(),high[1][0].max())
        np.testing.assert_equal(high[4][ix],low[4])
        torch.testing.assert_close(high[2][ix],low[2])
        torch.testing.assert_close(high[3][ix],low[3])
        self.assertEqual((low[4]<0).sum(),(high[4]<0).sum())
        for data in (low,high):
            _,_,h,y,_,_,_,_=data
            bad=y!=h
            self.assertEqual(int(bad.sum()),round(.1*int((y!=12).sum())))
            self.assertEqual(int((bad&(h!=12)).sum()),int(bad.sum())//2)

    def test_realized_per_source_timing_and_missingness(self):
        real=eligible=active=wall=0
        for seed in draw(102,8,77,32):
            _,data=capture(seed)
            b,_,_,_,src,_,_,info=data
            real+=(src>=0).sum()
            eligible+=info['eligible'].sum()
            active+=info['active'].sum()
            wall+=info['active'].size*SPAN
            for event,c,v in zip(b,src,info['view']):
                start,end=info['source_gaps'][v]
                self.assertFalse(start<=event.time<end)
                if c>=0:
                    start,end=info['target_gaps'][c]
                    self.assertFalse(start<=event.time<end)
                    self.assertIn(round(event.time/.25),info['clocks'][v])
        self.assertAlmostEqual(real/eligible,.90,delta=.02)
        self.assertAlmostEqual(real/wall,1.,delta=.05)
        self.assertAlmostEqual(real/active,1.31*.9,delta=.04)
