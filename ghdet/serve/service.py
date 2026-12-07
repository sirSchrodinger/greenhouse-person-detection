#!/usr/bin/env python3
"""The detection loop: frame source -> detector -> temporal gate -> event sink.

Sources and sinks are small duck-typed objects, so the loop does not know what a camera or a
notification is:

    source: iterable of (cam, t, img_bgr)                      (t = UNIX seconds)
    sink:   post(cam, t, rec, img, pre) -> bool                (True = delivered)
    covered (optional): covered(cam, t) -> bool                (another path already reported this visit)

Safety switches, because this runs unattended:
    mode "shadow"        decide and log, never post. Run a new gate or model like this first and
                         compare its log with the live path before letting it post.
    kill file            if the file exists, behave as shadow (no restart needed).
    daily cap            at most N posts per day; beyond that, log only.
    sink errors          counted, logged, never raised: the loop keeps running.
    detector disabled    (after repeated inference errors) frames are skipped and counted; the
                         heartbeat shows it, and a failover controller can act on that.

A heartbeat dict (frames and inferences per camera, last frame time, mode) is written atomically to
--heartbeat every 30 s.

Example with the bundled directory source (frames as <dir>/<cam>/<unix_ms>.jpg) and a JSON-lines sink:

    python -m ghdet.serve.service --onnx student.onnx --frames /data/frames --events /tmp/events \
        --mode shadow --heartbeat /tmp/hb.json
"""
import argparse
import collections
import json
import os
import sys
import time

from ghdet.serve.detector import DetectorDisabled
from ghdet.serve.gate import Gate, Visits

GATE_W, GATE_H = 640, 360


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


class DirectorySource(object):
    """Frames from <root>/<cam>/<unix_ms>.jpg, all cameras merged in time order. For replay and tests."""

    def __init__(self, root, cams=None):
        self.root = root
        self.cams = cams or sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))

    def __iter__(self):
        import cv2
        items = []
        for cam in self.cams:
            for f in os.listdir(os.path.join(self.root, cam)):
                stem, ext = os.path.splitext(f)
                if ext.lower() in (".jpg", ".jpeg", ".png") and stem.isdigit():
                    items.append((int(stem) / 1000.0, cam, os.path.join(self.root, cam, f)))
        for t, cam, p in sorted(items):
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is not None:
                yield cam, t, img


class JsonlSink(object):
    """Appends accepted events to <dir>/events.jsonl and writes the frame (and the "before" frame)."""

    def __init__(self, out_dir):
        self.dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

    def post(self, cam, t, rec, img, pre):
        import cv2
        stem = "%d-%s" % (int(t * 1000), cam)
        cv2.imwrite(os.path.join(self.dir, stem + ".jpg"), img)
        if pre is not None:
            cv2.imwrite(os.path.join(self.dir, stem + "-pre.jpg"), pre[1])
        with open(os.path.join(self.dir, "events.jsonl"), "a") as f:
            f.write(json.dumps(dict(rec, image=stem + ".jpg")) + "\n")
        return True


class Service(object):
    def __init__(self, detector, gate, sink, mode="shadow", kill_file=None, day_cap=150, covered=None,
                 log=None, conf_th=0.0):
        self.det, self.gate, self.sink = detector, gate, sink
        self.mode, self.kill_file, self.day_cap, self.covered = mode, kill_file, day_cap, covered
        self.log = log or (lambda rec: print(json.dumps(rec), flush=True))
        self.conf_th = conf_th
        self.stats = collections.Counter()
        self.per_cam = collections.defaultdict(collections.Counter)
        self.last_frame = {}
        self.posted_day = (None, 0)

    def live(self):
        return self.mode == "live" and not (self.kill_file and os.path.exists(self.kill_file))

    def _day_ok(self, t):
        day = time.strftime("%Y-%m-%d", time.localtime(t))
        d, n = self.posted_day
        if d != day:
            self.posted_day = (day, 0)
            n = 0
        return n < self.day_cap

    def step(self, cam, t, img):
        """One frame. Returns the gate's Out (or None)."""
        import cv2
        self.stats["frames"] += 1
        self.per_cam[cam]["frames"] += 1
        self.last_frame[cam] = t
        small = cv2.resize(img, (GATE_W, GATE_H), interpolation=cv2.INTER_AREA) if img.shape[:2] != (GATE_H, GATE_W) else img
        try:
            best, _all = self.det.best_person(small, conf_th=self.conf_th)
        except DetectorDisabled:
            self.stats["detector_disabled"] += 1
            return None
        except Exception as e:
            self.stats["inference_errors"] += 1
            self.log({"ts": round(t, 2), "cam": cam, "status": "inference_error", "err": str(e)[:80]})
            return None
        self.per_cam[cam]["inferences"] += 1
        score, box = (best if best else (0.0, None))
        out = self.gate.feed(cam, t, small, score, box)
        if out is None:
            return None
        rec = out.rec
        if out.accept:
            self.stats["accepted"] += 1
            if not self.live():
                rec["post"] = "shadow"
            elif self.covered is not None and self.covered(cam, t):
                rec["post"] = "covered"
            elif not self._day_ok(t):
                rec["post"] = "day_cap"
            else:
                try:
                    ok = bool(self.sink.post(cam, t, rec, small, out.pre))
                except Exception as e:
                    ok = False
                    rec["sink_err"] = str(e)[:80]
                rec["post"] = "posted" if ok else "sink_failed"
                if ok:
                    d, n = self.posted_day
                    self.posted_day = (d, n + 1)
                    self.stats["posted"] += 1
                else:
                    self.stats["sink_failures"] += 1
        self.log(rec)
        return out

    def heartbeat(self, now=None):
        now = time.time() if now is None else now
        mode = "live" if self.live() else ("shadow (kill file)" if self.mode == "live" else "shadow")
        return {"t": round(now, 1), "mode": mode,
                "detector_disabled": bool(getattr(self.det, "disabled", False)),
                "cams": {c: {"frames": v["frames"], "inferences": v["inferences"],
                             "last_frame_age_s": round(now - self.last_frame.get(c, 0.0), 1)}
                         for c, v in self.per_cam.items()},
                "stats": dict(self.stats)}

    def run(self, source, heartbeat_path=None, every_s=30.0):
        last = 0.0
        for cam, t, img in source:
            self.step(cam, t, img)
            if heartbeat_path and time.time() - last >= every_s:
                atomic_json(heartbeat_path, self.heartbeat())
                last = time.time()
        if heartbeat_path:
            atomic_json(heartbeat_path, self.heartbeat())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--frames", required=True, help="<dir>/<cam>/<unix_ms>.jpg")
    ap.add_argument("--events", required=True, help="output directory for accepted events")
    ap.add_argument("--mode", choices=("shadow", "live"), default="shadow")
    ap.add_argument("--kill-file", default="")
    ap.add_argument("--day-cap", type=int, default=150)
    ap.add_argument("--visits", default="", help="JSON file for the visit memory (empty = in memory)")
    ap.add_argument("--score-map", default="", help="JSON from ghdet.calibrate (optional)")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--heartbeat", default="")
    a = ap.parse_args(argv)

    from ghdet.calibrate import ScoreMap
    from ghdet.serve.detector import OnnxDetector
    det = OnnxDetector(a.onnx, device=a.device, score_map=ScoreMap.load(a.score_map) if a.score_map else None)
    src = DirectorySource(a.frames)
    gate = Gate(src.cams, Visits(a.visits or None))
    svc = Service(det, gate, JsonlSink(a.events), mode=a.mode, kill_file=a.kill_file or None, day_cap=a.day_cap)
    svc.run(src, a.heartbeat or None)
    print(json.dumps(svc.heartbeat()), file=sys.stderr)


if __name__ == "__main__":
    main()
