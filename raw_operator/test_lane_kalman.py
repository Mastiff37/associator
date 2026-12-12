import unittest
import numpy as np
from audit_lane_kalman import coefficient_prior, operator, filter_partition
from core import Report
from unknown_iterate import variable_scene


class LaneKalmanTest(unittest.TestCase):
    def test_exact_generator_and_derivative(self):
        for seed in (10, 29, 178):
            _, _, truth = variable_scene(seed, 3)
            t = np.linspace(0, 50, 33)
            h = np.vstack([operator(now)[:2] for now in t])
            coeff = np.linalg.lstsq(h, truth(t).transpose(0,2,1).reshape(-1,3), rcond=None)[0]
            np.testing.assert_allclose(operator(27.36)[:2] @ coeff, truth(27.36)[0].T, atol=1e-11)
            vel = (truth(27.361)[0]-truth(27.359)[0])/.002
            np.testing.assert_allclose(operator(27.36)[2:] @ coeff, vel.T, atol=1e-10)
        self.assertGreater(np.linalg.eigvalsh(coefficient_prior()).min(), 0.)

    def test_full_batch_posterior_agrees_with_final_filter_state(self):
        rng = np.random.default_rng(17)
        b = [Report(t, rng.normal(size=2), rng.normal(size=(2,4))) for t in range(7)]
        h = np.vstack([r.J @ operator(r.time) for r in b])
        coef = np.linalg.solve(np.linalg.inv(coefficient_prior()) + h.T @ h/.004**2,
                               h.T @ np.concatenate([r.z for r in b])/.004**2)
        x, _, _ = filter_partition(list(reversed(b)), np.zeros(len(b), dtype=int))
        np.testing.assert_allclose(x[0], operator(6)[:2] @ coef, atol=1e-9)
