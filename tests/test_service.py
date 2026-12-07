"""Service loop and detector post-processing, with a fake detector (no model file needed)."""
import os
import tempfile
import unittest

import numpy as np

from ghdet.calibrate import ScoreMap
from ghdet.serve import detector as Dt
from ghdet.serve.gate import Gate, Visits
from ghdet.serve.service import Service

CAM = "cam1"


class FakeDetector(object):
    """Scores from a script: one (score, box) per call."""

    def __init__(self, script):
        self.script = list(script)
        self.disabled = False

    def best_person(self, img, conf_th=0.0):
        s, box = self.script.pop(0)
        return ((s, box) if box else None), []


class Sink(object):
    def __init__(self, fail=False):
        self.posts, self.fail = [], fail

    def post(self, cam, t, rec, img, pre):
        if self.fail:
            raise IOError("relay down")
        self.posts.append((cam, t, rec))
        return True


def frame(x):
    im = np.full((360, 640, 3), 110, np.uint8)
    im[130:230, x:x + 40] = 20
    return im


def visit(n_quiet=40, n_person=6):
    """(score, box, img) for a quiet period then a walking person."""
    out = [(0.0, None, frame(0)) for _ in range(n_quiet)]
    for i in range(n_person):
        x = 200 + 25 * i
        out.append((0.87, [x, 130, x + 40, 230], frame(x)))
    return out


def mksvc(script, **kw):
    det = FakeDetector([(s, b) for s, b, _ in script])
    sink = Sink(kw.pop("fail", False))
    logs = []
    svc = Service(det, Gate([CAM], Visits()), sink, log=logs.append, **kw)
    return svc, sink, logs


def play(svc, script, t0=0.0):
    for i, (_s, _b, img) in enumerate(script):
        svc.step(CAM, t0 + i * 0.4, img)


class ServiceTest(unittest.TestCase):
    def test_shadow_mode_posts_nothing(self):
        sc = visit()
        svc, sink, logs = mksvc(sc, mode="shadow")
        play(svc, sc)
        self.assertEqual(sink.posts, [])
        self.assertEqual([r["post"] for r in logs if r.get("accept")], ["shadow"])

    def test_live_mode_posts_once_per_visit(self):
        sc = visit()
        svc, sink, logs = mksvc(sc, mode="live")
        play(svc, sc)
        self.assertEqual(len(sink.posts), 1)
        self.assertEqual(svc.stats["posted"], 1)

    def test_kill_file_turns_live_into_shadow(self):
        kill = os.path.join(tempfile.mkdtemp(), "off")
        open(kill, "w").close()
        sc = visit()
        svc, sink, logs = mksvc(sc, mode="live", kill_file=kill)
        play(svc, sc)
        self.assertEqual(sink.posts, [])
        self.assertEqual(svc.heartbeat()["mode"], "shadow (kill file)")

    def test_covered_and_day_cap(self):
        sc = visit()
        svc, sink, logs = mksvc(sc, mode="live", covered=lambda cam, t: True)
        play(svc, sc)
        self.assertEqual([r["post"] for r in logs if r.get("accept")], ["covered"])
        sc = visit()
        svc, sink, logs = mksvc(sc, mode="live", day_cap=0)
        play(svc, sc)
        self.assertEqual([r["post"] for r in logs if r.get("accept")], ["day_cap"])

    def test_sink_failure_is_counted_not_raised(self):
        sc = visit()
        svc, sink, logs = mksvc(sc, mode="live", fail=True)
        play(svc, sc)
        self.assertEqual(svc.stats["sink_failures"], 1)

    def test_disabled_detector_is_counted(self):
        class Dead(object):
            disabled = True

            def best_person(self, img, conf_th=0.0):
                raise Dt.DetectorDisabled("x")
        svc = Service(Dead(), Gate([CAM], Visits()), Sink(), log=lambda r: None)
        svc.step(CAM, 0.0, frame(0))
        self.assertEqual(svc.stats["detector_disabled"], 1)
        self.assertTrue(svc.heartbeat()["detector_disabled"])


class PostProcess(unittest.TestCase):
    def test_best_box_is_chosen_by_raw_score_not_mapped_score(self):
        # the map is flat below 0.6, so both boxes map to the same value; raw decides
        m = ScoreMap([[0.0, 0.3], [0.6, 0.3], [1.0, 1.0]])
        sc = np.array([[0.40, 0.1], [0.55, 0.1], [0.2, 0.9]])
        bx = np.array([[0.2, 0.5, 0.1, 0.2], [0.7, 0.5, 0.1, 0.2], [0.5, 0.5, 0.2, 0.2]])
        best, found = Dt.persons(sc, bx, 640, 360, conf_th=0.0, score_map=m)
        self.assertEqual(len(found), 2)                    # the third query is a vehicle
        self.assertAlmostEqual(best[0], 0.3)
        self.assertEqual(best[1][0], int((0.7 - 0.05) * 640))

    def test_preprocess_shape_and_range(self):
        img = np.random.default_rng(0).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
        x = Dt.preprocess(img)
        self.assertEqual(x.shape, (1, 3, 640, 640))
        self.assertTrue(0.0 <= x.min() and x.max() <= 1.0)


if __name__ == "__main__":
    unittest.main()
