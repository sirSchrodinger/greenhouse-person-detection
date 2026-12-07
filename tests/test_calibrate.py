import unittest

import numpy as np

from ghdet.calibrate import ScoreMap, knots_of, quantile_map


class QuantileMap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.old_neg = rng.beta(2, 8, 4000)              # old model: negatives low
        self.new_neg = rng.beta(1.2, 6, 4000)            # new model: other scale
        self.h, self.top, self.mtop = quantile_map(self.new_neg, self.old_neg)

    def test_monotone_knots(self):
        k = knots_of(self.h, self.top)
        xs = [a for a, _ in k]
        ys = [b for _, b in k]
        self.assertEqual(xs, sorted(xs))
        self.assertTrue(all(b2 >= b1 for b1, b2 in zip(ys, ys[1:])))
        self.assertEqual(k[-1], [1.0, 1.0])

    def test_equal_fp_rate_at_every_threshold(self):
        m = ScoreMap(knots_of(self.h, self.top))
        mapped = m.array(self.new_neg)
        for t in (0.2, 0.3, 0.4, 0.5):
            fp_old = (self.old_neg >= t).mean()
            fp_new = (mapped >= t).mean()
            self.assertLess(abs(fp_old - fp_new), 0.01, (t, fp_old, fp_new))

    def test_scalar_and_array_agree(self):
        m = ScoreMap(knots_of(self.h, self.top))
        xs = np.linspace(0, 1, 57)
        self.assertTrue(np.allclose([m(x) for x in xs], m.array(xs)))


if __name__ == "__main__":
    unittest.main()
