"""Whole-scene learned affinity with a time-conditioned track latent."""
import torch
from torch import nn
from relation import RelationPartition

class TemporalRelation(RelationPartition):
    def __init__(self,state_dim=4,width=64):
        super().__init__(state_dim,width)
        self.temporal_key=nn.Linear(width,24,bias=False)
        self.temporal_slot=nn.Linear(width,24*3+2)
        nn.init.zeros_(self.temporal_slot.weight)
        nn.init.zeros_(self.temporal_slot.bias)

    def track_scores(self,h,q,dt,bias):
        score=super().track_scores(h,q,dt,bias)
        coeff=self.temporal_slot(q)
        keys=self.temporal_key(h)
        lin,curve,drift=coeff[:,:72].chunk(3,dim=-1)
        # Continuous relative time, not a window. Per-track coefficients
        # allow a distinct representation on either side of the anchor.
        short=(dt*.48).tanh()
        long=(dt*.14).tanh()
        score=score+(keys@lin.T)*short/4.89898
        score=score+(keys@curve.T)*(short.square()-.35)/4.89898
        score=score+(keys@drift.T)*long/4.89898
        # Residual learned temporal envelope; positive width, no hard gates.
        shift=1.5*coeff[:,72].tanh()
        width=(.8*coeff[:,73].tanh()).exp()
        new=-.25*((dt-shift)/width).square().clamp(max=48)
        return score+(new-bias)
