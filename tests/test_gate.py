"""The temporal gate on synthetic frames: a dark 40x100 rectangle is the 'person'."""
import os
import tempfile
import unittest

import numpy as np

from ghdet.serve import gate as G

CAM = "cam3"
DT = 0.4


def frame(seed=0, sq=None):
    rng = np.random.RandomState(seed)
    im = np.full((360, 640, 3), 110, np.uint8) + rng.randint(0, 3, (360, 640, 3)).astype(np.uint8)
    if sq:
        x, y, w, h = sq
        im[y:y + h, x:x + w] = 20
    return im


def mkgate(**cfg):
    d = tempfile.mkdtemp()
    return G.Gate([CAM], G.Visits(os.path.join(d, "visits.json")), **cfg)


def run(gate, t0, scores, moving=True, x0=200, step=25, cam=CAM):
    outs = []
    for i, s in enumerate(scores):
        t = t0 + i * DT
        x = x0 + (step * i if moving else 0)
        img = frame(i + int(t0), (x, 130, 40, 100))
        box = [x, 130, x + 40, 230] if s > 0.1 else None
        o = gate.feed(cam, t, img, s, box)
        if o is not None:
            outs.append((t, o))
    return outs


class Accept(unittest.TestCase):
    def test_walking_person_is_accepted_once_and_the_visit_stays_quiet(self):
        g = mkgate()
        run(g, 0, [0.0] * 40)
        outs = run(g, 100, [0.0, 0.45, 0.72, 0.87, 0.87, 0.85, 0.8, 0.8, 0.8, 0.8])
        acc = [o for _, o in outs if o.accept]
        self.assertEqual(len(acc), 1)
        r = acc[0].rec
        self.assertEqual((r["status"], r["ok"], r["why"], r["accept"]), ("seen", True, [], True))
        self.assertGreaterEqual(r["peak"], 0.65)
        self.assertGreater(r["motion"], 2.0)
        self.assertEqual(len(outs), 1)

    def test_pre_roll_frame_is_taken_from_3_to_6_seconds_before(self):
        g = mkgate()
        run(g, 0, [0.0] * 40)
        outs = run(g, 100, [0.0] * 10 + [0.8, 0.87, 0.87, 0.87])
        o = [o for _, o in outs if o.accept][0]
        self.assertIsNotNone(o.pre)
        self.assertTrue(3.0 <= o.rec["ts"] - o.pre[0] <= 6.0)

    def test_still_person_with_a_high_peak_is_accepted(self):
        g = mkgate()
        run(g, 0, [0.0] * 40)
        self.assertTrue(any(o.accept for _, o in run(g, 100, [0.9, 0.9, 0.9], moving=False)))

    def test_new_accept_after_the_cooldown(self):
        g = mkgate()
        run(g, 0, [0.0] * 40)
        a = run(g, 100, [0.8, 0.87, 0.87])
        b = run(g, 150, [0.8, 0.87, 0.87])
        c = run(g, 230, [0.8, 0.87, 0.87])
        self.assertEqual([sum(o.accept for _, o in x) for x in (a, b, c)], [1, 0, 1])


class Reject(unittest.TestCase):
    def test_a_rejected_detection_does_not_start_the_accept_cooldown(self):
        g = mkgate()
        run(g, 0, [0.0] * 40)
        first = run(g, 100, [0.55, 0.57, 0.56])
        later = run(g, 101.5, [0.6, 0.87, 0.87])
        self.assertTrue(first and not any(o.accept for _, o in first))
        self.assertEqual(first[0][1].rec["why"], ["peak"])
        self.assertTrue(any(o.accept for _, o in later))

    def test_rejected_log_lines_are_throttled(self):
        g = mkgate()
        run(g, 0, [0.0] * 40)
        self.assertEqual(len(run(g, 100, [0.55, 0.56, 0.55, 0.57, 0.56, 0.55, 0.55, 0.56, 0.55, 0.57])), 1)
        self.assertEqual(len(run(g, 170, [0.55, 0.56, 0.55])), 1)

    def test_static_object_is_rejected_for_peak_and_stillness(self):
        g = mkgate()
        run(g, 0, [0.0] * 40)
        outs = run(g, 100, [0.52] * 12, moving=False)
        self.assertTrue(outs and not any(o.accept for _, o in outs))
        self.assertEqual(sorted(outs[0][1].rec["why"]), ["peak", "still"])

    def test_spot_rule_needs_four_earlier_visits_and_a_peak_below_075(self):
        g = mkgate()
        for k in range(4):
            g.visits.note(CAM, (220.0, 180.0), 1000.0 + k * 1000.0, 0.7)
        run(g, 6000.0 - 20, [0.0] * 40)
        weak = run(g, 6100.0, [0.7, 0.7, 0.7], x0=200, step=2)
        self.assertFalse(any(o.accept for _, o in weak))
        self.assertIn("spot", weak[0][1].rec["why"])
        strong = run(g, 6200.0, [0.8, 0.8, 0.8], x0=200, step=2)
        self.assertTrue(any(o.accept for _, o in strong))

    def test_warm_up_returns_nothing(self):
        self.assertEqual(run(mkgate(), 0, [0.9] * 20), [])

    def test_a_gap_between_frames_starts_a_new_sequence(self):
        g = mkgate(WARM_S=0.0)
        self.assertEqual(run(g, 0, [0.9]) + run(g, 30, [0.9]), [])

    def test_boxes_that_jump_are_not_one_thing(self):
        g = mkgate(WARM_S=0.0)
        outs = [g.feed(CAM, i * DT, frame(i, (x, 130, 40, 100)), 0.9, [x, 130, x + 40, 230])
                for i, x in enumerate((20, 520, 20))]
        self.assertEqual([o for o in outs if o], [])

    def test_clutter_cell_without_movement_is_not_accepted_unless_strong(self):
        box = [300, 140, 340, 240]
        key = G.cell_key(box)
        for score, status, acc in ((0.72, "clutter", False), (0.86, "seen", True)):
            g = mkgate(WARM_S=0.0, clutter_fn=lambda cam: {key})
            outs = [o for o in (g.feed(CAM, i * DT, frame(i, (300, 140, 40, 100)), score, box) for i in range(8)) if o]
            self.assertEqual(len(outs), 1)
            self.assertEqual((outs[0].rec["status"], outs[0].accept), (status, acc))

    def test_a_blob_that_moves_through_a_clutter_cell_still_counts(self):
        key = G.cell_key([300, 140, 340, 240])
        g = mkgate(WARM_S=0.0, clutter_fn=lambda cam: {key})
        self.assertTrue(any(o.accept for _, o in run(g, 0, [0.9] * 5, x0=250, step=30)))

    def test_feature_failure_is_logged_and_never_accepted(self):
        g = mkgate(WARM_S=0.0)
        g.visits.recur = lambda *a: 1 / 0
        outs = run(g, 0, [0.9, 0.9, 0.9])
        self.assertTrue(outs and not any(o.accept for _, o in outs))
        self.assertEqual(outs[0][1].rec["why"], ["feature_error"])

    def test_unknown_setting_is_refused(self):
        with self.assertRaises(KeyError):
            mkgate(NOPE=1)


class VisitsFile(unittest.TestCase):
    def test_survives_a_restart(self):
        p = os.path.join(tempfile.mkdtemp(), "v.json")
        v = G.Visits(p)
        v.note(CAM, (10.0, 10.0), 1000.0, 0.7)
        v2 = G.Visits(p)
        self.assertEqual(v2.recur(CAM, (12.0, 11.0), 2000.0), 1)
        self.assertEqual(v2.recur(CAM, (200.0, 11.0), 2000.0), 0)


if __name__ == "__main__":
    unittest.main()
