"""ghdet.dataset on a synthetic archive: no real frames needed."""
import argparse
import collections
import io
import json
import os
import random
import tempfile
import unittest
from contextlib import redirect_stdout

from ghdet import dataset as D

CLUTTER_BOX = [100.0, 100.0, 140.0, 180.0]        # a "bucket" that sits in the same place every frame


def synth(days=6, cams=("c1", "c2"), step_s=60, seed=0):
    """Frames every step_s from 06:00 to 18:00. Every frame has the clutter box (teacher 0.5).
    10 % of frames have a confident person, 5 % an ambiguous one."""
    rng = random.Random(seed)
    recs = []
    for d in range(days):
        day = "2026-09-%02d" % (10 + d)
        for cam in cams:
            for sec in range(6 * 3600, 18 * 3600, step_s):
                hh, mm, ss = sec // 3600, (sec // 60) % 60, sec % 60
                pb = [CLUTTER_BOX + [0.5]]
                u = rng.random()
                if u < 0.15:                                 # people: anywhere, any size
                    x, y, h = rng.uniform(300, 1500), rng.uniform(250, 750), rng.uniform(90, 300)
                    pb.append([round(x, 1), round(y, 1), round(x + h * 0.4, 1), round(y + h, 1),
                               0.85 if u < 0.10 else 0.45])
                recs.append({"path": "%s/%s/%05d.jpg" % (cam, day, sec), "cam": cam, "day": day,
                             "time": "%sT%02d:%02d:%02d" % (day, hh, mm, ss), "trigger": "periodic",
                             "W": 1920, "H": 1080, "ps": max(b[4] for b in pb), "pb": pb, "vs": 0.0, "vb": []})
    return recs


def args(tmp, **over):
    a = dict(teacher=os.path.join(tmp, "teacher.jsonl"), out=os.path.join(tmp, "out"), labels="", broken="",
             pos_person=0.60, neg_person=0.30, pos_vehicle=0.60, neg_vehicle=0.30, alarm_pos=0.35,
             alarm_trigger="person_alarm", clutter_frames=25, clutter_days=3, clutter_score=0.25, block_hours=2,
             guard_min=5.0, neg_ratio=2.0, val_cap=2500, conflict=0.60, cluster_cap=3, human_first=1, seed=1337)
    a.update(over)
    return argparse.Namespace(**a)


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class DatasetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.recs = synth()
        write(os.path.join(self.tmp, "teacher.jsonl"), self.recs)

    def build(self, **over):
        with redirect_stdout(io.StringIO()):
            return D.build(args(self.tmp, **over))

    def test_split_is_by_block_and_guard_band_holds(self):
        out, gap, stat = self.build()
        self.assertGreaterEqual(gap, 5 * 60)
        self.assertGreater(stat["guard_band_dropped"], 0)
        part_of = {}
        for name, rows in out.items():
            for r in rows:
                key = (r["day"], r["block"])
                self.assertEqual(part_of.setdefault(key, name), name, "a (day, block) was split across parts")
        self.assertEqual(set(part_of.values()), {"train", "val", "test"})

    def test_static_clutter_is_found_and_never_taught(self):
        out, _gap, _stat = self.build()
        with open(os.path.join(self.tmp, "out", "clutter.json")) as f:
            cells = json.load(f)
        self.assertEqual({c[0] for c in cells}, {"c1", "c2"})
        for rows in out.values():
            for r in rows:
                self.assertFalse(any(b[1:5] == CLUTTER_BOX for b in r["boxes"]))
        self.assertTrue(any(r["hard_neg"] > 0 and not r["boxes"] for r in out["train"]))

    def test_ambiguous_teacher_boxes_drop_the_frame(self):
        _out, _gap, stat = self.build()
        self.assertGreater(sum(v for k, v in stat.items() if k.endswith("_ambiguous_dropped")), 0)

    def test_negatives_are_balanced_two_to_one_in_train(self):
        out, _gap, _stat = self.build()
        pos = sum(1 for r in out["train"] if r["boxes"])
        neg = sum(1 for r in out["train"] if not r["boxes"])
        self.assertEqual(neg, 2 * pos)

    def test_human_no_against_a_confident_teacher_drops_the_frame(self):
        conf = [r for r in self.recs if any(b[4] >= 0.85 for b in r["pb"])]
        weak = [r for r in self.recs if any(b[4] == 0.45 for b in r["pb"])]
        labels = [{"path": r["path"], "label": "no", "cls": 0} for r in conf[:20] + weak[:20]]
        write(os.path.join(self.tmp, "labels.jsonl"), labels)
        out, _gap, stat = self.build(labels=os.path.join(self.tmp, "labels.jsonl"), cluster_cap=0)
        dropped = sum(v for k, v in stat.items() if k.endswith("_human_conflict_dropped"))
        used = sum(v for k, v in stat.items() if k.endswith("_human_no"))
        self.assertGreater(dropped, 0)
        self.assertGreater(used, 0)
        taught = {r["path"]: r for rows in out.values() for r in rows}
        leaked = [r["path"] for r in conf[:20] if r["path"] in taught]
        self.assertEqual(leaked, [])

    def test_cluster_cap_limits_human_labels_per_cluster(self):
        # 40 'yes' labels on one spot of one camera (same box) in training blocks
        recs = [r for r in self.recs if r["cam"] == "c1"]
        labels = [{"path": r["path"], "label": "yes", "cls": 0, "box": [500, 400, 560, 560]} for r in recs[:400]]
        write(os.path.join(self.tmp, "labels.jsonl"), labels)
        with redirect_stdout(io.StringIO()):
            a = args(self.tmp, labels=os.path.join(self.tmp, "labels.jsonl"), cluster_cap=3)
            recs_all = D.read_jsonl(a.teacher)
            for d in recs_all:
                d["_sec"] = D.seconds_of_day(d["time"])
            split = D.BlockSplit({d["day"] for d in recs_all}, 2, 5.0)
            human, raw = D.load_human_labels(a.labels)
            chosen, groups = D.cluster_cap(recs_all, human, raw, split, set(), 3)
        per = collections.Counter(k for k in groups)
        self.assertTrue(all(len(v) >= 1 for v in groups.values()))
        for k, lst in groups.items():
            self.assertLessEqual(len([p for _d, _s, p in lst if p in chosen]), 3)
        self.assertLess(len(chosen), sum(len(v) for v in groups.values()))
        self.assertTrue(per)


if __name__ == "__main__":
    unittest.main()
