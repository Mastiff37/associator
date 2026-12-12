import unittest

import torch

from moderate_repair_cases import moderate_case, training_case


class ModerateCases(unittest.TestCase):
    def test_corruption_count_determinism_and_no_slot_changes(self):
        for seed in range(632000, 632048):
            _, _, h, y, k = moderate_case(seed)
            _, _, again, _, _ = moderate_case(seed)
            self.assertTrue(torch.equal(h, again))
            self.assertEqual(set(h[h != k].tolist()), set(y[y != k].tolist()))
            errors = (h != y).sum().item()
            if seed % 4:
                self.assertIn(errors, range(5, 13))
            else:
                self.assertEqual(errors, 0)

    def test_replay_and_moderate_each_cover_positive_counts(self):
        for step in range(1, 81):
            _, _, h, y, _ = training_case(step)
            errors = (h != y).sum().item()
            if (step // 4) % 10 < 3:
                self.assertLessEqual(errors, 4)
            elif step % 4:
                self.assertGreaterEqual(errors, 5)


if __name__ == '__main__':
    unittest.main()
