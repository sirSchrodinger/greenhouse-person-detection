import unittest

import numpy as np

from ghdet import metrics as M


def brute_auc(s, y, w=None):
    w = np.ones(len(s)) if w is None else w
    num = den = 0.0
    for i in range(len(s)):
        for j in range(len(s)):
            if y[i] == 1 and y[j] == 0:
                ww = w[i] * w[j]
                den += ww
                num += ww * (1.0 if s[i] > s[j] else 0.5 if s[i] == s[j] else 0.0)
    return num / den


class Auc(unittest.TestCase):
    def test_matches_pairwise_definition_with_ties_and_weights(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            n = 40
            y = rng.integers(0, 2, n)
            y[0], y[1] = 0, 1
            s = np.round(rng.random(n), 1)              # many ties
            w = rng.random(n) + 0.1
            self.assertAlmostEqual(M.auc_w(s, y), brute_auc(s, y), places=12)
            self.assertAlmostEqual(M.auc_w(s, y, w), brute_auc(s, y, w), places=12)

    def test_perfect_and_reversed(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(M.auc_w(np.array([.1, .2, .8, .9]), y), 1.0)
        self.assertEqual(M.auc_w(np.array([.9, .8, .2, .1]), y), 0.0)


class IsoFp(unittest.TestCase):
    def test_each_model_gets_the_threshold_for_its_own_fp_rate(self):
        y = np.array([0] * 100 + [1] * 50)
        a = np.concatenate([np.linspace(0, 0.5, 100), np.linspace(0.3, 1.0, 50)])
        b = a * 0.5                                       # same ranking, other calibration
        ra = M.iso_fp(a, y)
        rb = M.iso_fp(b, y)
        for (rec_a, fp_a, _), (rec_b, fp_b, _) in zip(ra, rb):
            self.assertAlmostEqual(rec_a, rec_b)
            self.assertAlmostEqual(fp_a, fp_b)
        self.assertLessEqual(ra[0][1], 0.02)          # strictly below the k-th negative: FP <= target
        self.assertGreater(ra[0][1], 0.0)

    def test_weighted_and_unweighted_conventions(self):
        """Unit weights: the weighted version lets through up to round(h n) negatives, the unweighted
        one strictly fewer (one less). Both stay at or under the target; they differ by <= 1 negative."""
        rng = np.random.default_rng(1)
        y = np.array([0] * 200 + [1] * 60)
        s = np.concatenate([rng.random(200) * 0.7, rng.random(60) * 0.6 + 0.4])
        u = M.iso_fp(s, y)
        w = M.iso_fp(s, y, np.ones(len(s)))
        for h, (r1, f1, _), (r2, f2, _) in zip(M.TARGETS, u, w):
            self.assertLessEqual(f1, h + 1e-12)
            self.assertLessEqual(f2, h + 1e-12)
            self.assertLessEqual(abs(f1 - f2), 1 / 200 + 1e-12)
            self.assertLessEqual(r1, r2)

    def test_fixed_threshold_would_mislead(self):
        """Same ranking, different calibration: at a fixed 0.5 the two models look different,
        at equal FP they are identical. This is why decisions use iso-FP."""
        y = np.array([0] * 100 + [1] * 50)
        a = np.concatenate([np.linspace(0, 0.6, 100), np.linspace(0.4, 1.0, 50)])
        b = a ** 2
        f = M.paired_flips(a, b, y, target=None)
        self.assertGreater(f["fixed"] + f["broken"], 0)
        f2 = M.paired_flips(a, b, y, target=0.05)
        self.assertEqual(f2["fixed"] + f2["broken"], 0)


class Clusters(unittest.TestCase):
    def test_a_repeated_object_counts_once(self):
        rows = [{"cam": "c1", "day": "d", "sec": i, "box": [100, 100, 140, 200]} for i in range(10)]
        rows.append({"cam": "c2", "day": "d", "sec": 5, "box": [500, 100, 540, 200]})
        y = np.array([1] * 11)
        w = M.cluster_weights(rows, y)
        self.assertAlmostEqual(w[:10].sum(), 1.0)
        self.assertAlmostEqual(w[10], 1.0)

    def test_positive_groups(self):
        rows = [{"day": "a", "sec": 100}, {"day": "a", "sec": 200}, {"day": "a", "sec": 8000}, {"day": "b", "sec": 100}]
        self.assertEqual(M.positive_groups(rows, [1, 1, 1, 0]), 2)


class SeedRule(unittest.TestCase):
    def test_gain_must_exceed_spread(self):
        g, s, worst, v = M.seed_rule([0.976], [0.990, 0.985, 0.979])
        self.assertAlmostEqual(g, 0.984666667 - 0.976, places=6)
        self.assertAlmostEqual(s, 0.011)
        self.assertEqual(v, "no gain (<= spread)")
        g, s, worst, v = M.seed_rule([0.976], [0.9842, 0.9840, 0.9845])
        self.assertEqual(v, "gain > spread")

    def test_reference_spread_counts_too(self):
        _g, s, _w, _v = M.seed_rule([0.95, 0.99], [0.98, 0.981])
        self.assertAlmostEqual(s, 0.04)


class Bootstrap(unittest.TestCase):
    def test_clearly_better_model(self):
        rng = np.random.default_rng(2)
        n0, n1 = 300, 60
        y = np.array([0] * n0 + [1] * n1)
        rows = [{"day": "d%d" % (i % 6), "sec": (i * 997) % 80000} for i in range(n0 + n1)]
        base = np.concatenate([rng.random(n0) * 0.8, rng.random(n1) * 0.8 + 0.1])
        S = {"ref": base, "c0": base + y * 0.2, "c1": base + y * 0.21, "c2": base + y * 0.19}
        md, lo, hi, p0, _ps, n, sk = M.bootstrap_diff(rows, y, np.ones(len(y)), S, ["ref"], ["c0", "c1", "c2"], B=200)
        self.assertGreater(lo, 0)
        self.assertEqual(p0, 1.0)
        self.assertEqual(n + sk, 200)


if __name__ == "__main__":
    unittest.main()
