"""export_onnx.compare: rows in another order are fine, a wrong score or a wrong box is not."""
import unittest

import numpy as np

from ghdet.export_onnx import compare


class ExportCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.s, self.b = rng.random((2, 300, 2)), rng.random((2, 300, 4))

    def test_identical(self):
        self.assertEqual(compare(self.s, self.b, self.s, self.b), (0.0, 0.0))

    def test_swapped_rows_pass(self):
        p = np.random.default_rng(1).permutation(300)
        self.assertEqual(compare(self.s, self.b, self.s[:, p], self.b[:, p]), (0.0, 0.0))

    def test_one_wrong_score_is_seen(self):
        s = self.s.copy()
        s[1, 17, 0] += 2e-3
        self.assertGreaterEqual(compare(self.s, self.b, s, self.b)[0], 1e-3)

    def test_one_wrong_box_is_seen(self):
        b = self.b.copy()
        b[0, 5, 2] += 5e-3
        self.assertGreaterEqual(compare(self.s, self.b, self.s, b)[1], 1e-3)

    def test_scores_on_the_wrong_boxes_are_seen(self):
        self.assertGreaterEqual(compare(self.s, self.b, self.s[:, ::-1], self.b)[0], 1e-3)


if __name__ == "__main__":
    unittest.main()
