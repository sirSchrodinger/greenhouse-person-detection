"""Temporal gate: turn per-frame detector scores into "a person arrived" decisions. No I/O apart from a
small JSON file of past visits, so the same code runs live and in replay.

Input per camera and frame: (t, img, best, box), where best / box is the detector's top person
detection on a 640x360 frame (or None).

Rule: a person is "seen" when at least NEED of the last WIN frames score >= TH with boxes that stay
together (consecutive centres closer than JUMP_PX). Measured on 10 recorded cases with the detector run
on every frame (3 fps): real people held >= 0.5 for 13-177 frames (4-46 s); the false alarms of the
old single-frame check (a glint, a bird, an animal) and a quiet reference clip never reached 0.5
(max 0.45). In four hours of live use the gate reported the first event of a visit a median 10 s
earlier than the old path (ahead in 16 of 18 visits).

Then three cheap features separate people from static look-alikes (a pile of wood or a bucket that
scores 0.50-0.60 again and again; people peaked >= 0.75):
    peak    best score in the window              (< MIN_PEAK                            -> "peak")
    motion  mean grey-level change inside the box  (< MOTION_MIN and peak < MOTION_PEAK_OK -> "still")
    recur   earlier finished visits at this spot   (>= STATIC_N and peak < STATIC_PEAK_OK -> "spot")
A detection that is weak, not moving, and inside a learned static-clutter cell is "clutter"; a
detection with peak >= CLUTTER_PEAK_OK passes even there (people do stand still at known spots).

Cooldown: only an ACCEPTED detection starts the accept cooldown. An earlier version started it at
the first detection of a visit, also when that detection was rejected (someone entering the frame at
0.57), and so hid the same visit's 0.87 frames a few seconds later: 4 of the 5 events it missed.

feed() returns None or Out(rec, accept, pre):
    rec     dict for the log (status, scores, box, features, accept)
    accept  True: this frame starts a new detection, the caller may post an event
    pre     (t, img) of the same camera 3-6 s earlier, for a "before" picture, or None
"""
import collections
import json
import math
import os

import numpy as np

W, H = 640, 360
SW, SH = 160, 90          # small grey frame for the motion feature (factor 4)

DEFAULTS = dict(
    TH=0.5, NEED=2, WIN=3,
    MIN_PEAK=0.65, MOTION_MIN=2.0, MOTION_PEAK_OK=0.80, STATIC_N=4, STATIC_PEAK_OK=0.75,
    COOL_ACCEPT=120.0,        # after an accepted detection the camera stays quiet this long (s)
    COOL_LOG=60.0,            # a rejected evaluation is logged at most this often per camera (s)
    WARM_S=15.0,              # after start: only fill the buffers
    GAP_S=5.0,                # a gap between frames longer than this starts a new sequence
    RING_S=6.0, PRE_MIN_S=3.0,  # "before" picture: oldest frame of the last RING_S seconds, if >= PRE_MIN_S old
    DISP_MIN_PX=0.03 * W,     # a blob that moves this much is not clutter
    CLUTTER_PEAK_OK=0.80,     # this strong is not clutter even standing still in a clutter cell
    JUMP_PX=160.0,            # consecutive hit boxes must stay within this distance (px of 640)
)


# ------------------------------------------------------------------------------------- features
def grey_small(img):
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(cv2.resize(g, (SW, SH), interpolation=cv2.INTER_AREA), (3, 3), 0)


def box_motion(greys, box, w=W, h=H, pad=2):
    """Mean absolute grey difference between consecutive small frames inside the box and outside it.
    (None, None) with fewer than 2 frames or a degenerate box."""
    import cv2
    if len(greys) < 2 or not box or box[2] - box[0] < 4 or box[3] - box[1] < 4:
        return None, None
    fx, fy = SW / float(w), SH / float(h)
    x1 = max(0, int(box[0] * fx) - pad)
    y1 = max(0, int(box[1] * fy) - pad)
    x2 = min(SW, int(math.ceil(box[2] * fx)) + pad)
    y2 = min(SH, int(math.ceil(box[3] * fy)) + pad)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None, None
    mask = np.ones((SH, SW), bool)
    mask[y1:y2, x1:x2] = False
    ins, outs = [], []
    for a, b in zip(greys, greys[1:]):
        d = cv2.absdiff(a, b)
        ins.append(float(d[y1:y2, x1:x2].mean()))
        outs.append(float(d[mask].mean()) if mask.any() else 0.0)
    return sum(ins) / len(ins), sum(outs) / len(outs)


class Visits(object):
    """Distinct visits at one spot within the last `horizon_s`. A detection within `merge_s` of an
    earlier one at (nearly) the same place extends that visit; otherwise a new visit starts.
    Survives restarts (small JSON file, written atomically). path=None keeps it in memory."""

    def __init__(self, path=None, horizon_s=86400.0, merge_s=300.0, radius=24.0):
        self.path, self.horizon, self.merge, self.radius = path, float(horizon_s), float(merge_s), float(radius)
        self.items = []
        if path:
            try:
                with open(path) as f:
                    self.items = [e for e in json.load(f)
                                  if isinstance(e, dict) and {"cam", "cx", "cy", "t0", "t1"} <= set(e)]
            except (OSError, ValueError):
                self.items = []

    def _near(self, e, cam, ctr):
        return e["cam"] == cam and math.hypot(e["cx"] - ctr[0], e["cy"] - ctr[1]) <= self.radius

    def recur(self, cam, ctr, now):
        """Finished visits at this spot in the horizon (a visit this detection would extend does not count)."""
        return sum(1 for e in self.items if self._near(e, cam, ctr) and now - e["t1"] > self.merge
                   and now - e["t1"] <= self.horizon)

    def note(self, cam, ctr, now, peak=None):
        for e in self.items:
            if self._near(e, cam, ctr) and 0 <= now - e["t1"] <= self.merge:
                e["t1"] = now
                if peak is not None:
                    e["peak"] = max(e.get("peak", 0.0), float(peak))
                self._save(now)
                return
        self.items.append({"cam": cam, "cx": round(float(ctr[0]), 1), "cy": round(float(ctr[1]), 1),
                           "t0": now, "t1": now, "peak": float(peak or 0.0)})
        self._save(now)

    def _save(self, now):
        self.items = [e for e in self.items if now - e["t1"] <= self.horizon]
        if not self.path:
            return
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(self.items, f)
            os.replace(tmp, self.path)
        except OSError:
            pass


# ------------------------------------------------------------------------------------- the gate
class Out(object):
    __slots__ = ("rec", "accept", "pre")

    def __init__(self, rec, accept, pre):
        self.rec, self.accept, self.pre = rec, accept, pre


def box_center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def consistent(hits, jump):
    cs = [box_center(h[2]) for h in hits]
    return all(math.hypot(c2[0] - c1[0], c2[1] - c1[1]) < jump for c1, c2 in zip(cs, cs[1:]))


def movement(hits):
    cs = [box_center(h[2]) for h in hits]
    return max([math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(cs, cs[1:])] or [0.0])


def cell_key(box):
    """Clutter cell of a box on a 16 x 16 grid over the 640x360 frame: "row,col"."""
    cx, cy = (box[0] + box[2]) / 2.0 / W, (box[1] + box[3]) / 2.0 / H
    return "%d,%d" % (min(15, max(0, int(cy * 16))), min(15, max(0, int(cx * 16))))


class _Cam(object):
    def __init__(self, win):
        self.hist = collections.deque(maxlen=win)     # (t, best, box)
        self.greys = collections.deque(maxlen=win)    # small grey frames, aligned with hist
        self.ring = collections.deque()               # (t, img) of the last RING_S seconds
        self.t_first = None
        self.last_accept = -1e18
        self.last_log = -1e18


class Gate(object):
    def __init__(self, cams, visits, clutter_fn=None, **cfg):
        c = dict(DEFAULTS)
        for k, v in cfg.items():
            if k not in c:
                raise KeyError("unknown setting %r" % k)
            c[k] = v
        self.c = c
        self.visits = visits
        self.clutter_fn = clutter_fn or (lambda cam: ())
        self.cams = {cam: _Cam(c["WIN"]) for cam in cams}

    def feed(self, cam, t, img, best, box):
        c, st = self.c, self.cams[cam]
        if st.hist and t - st.hist[-1][0] > c["GAP_S"]:
            st.hist.clear()
            st.greys.clear()                          # the camera was away: do not mix two sequences
        if st.t_first is None:
            st.t_first = t
        st.hist.append((t, float(best), tuple(box) if box else None))
        st.greys.append(grey_small(img))
        st.ring.append((t, img))
        while st.ring and t - st.ring[0][0] > c["RING_S"]:
            st.ring.popleft()
        if t - st.t_first < c["WARM_S"]:
            return None
        hits = [h for h in st.hist if h[1] >= c["TH"] and h[2]]
        if len(hits) < c["NEED"] or not consistent(hits, c["JUMP_PX"]):
            return None
        box_now = hits[-1][2]
        mv = movement(hits)
        ctr = box_center(box_now)
        base = {"ts": round(t, 2), "cam": cam, "scores": [round(h[1], 3) for h in st.hist], "box": list(box_now),
                "move_px": round(mv, 1)}
        peak = max(h[1] for h in st.hist)
        if mv < c["DISP_MIN_PX"] and peak < c["CLUTTER_PEAK_OK"] and cell_key(box_now) in set(self.clutter_fn(cam) or ()):
            if t - st.last_log < c["COOL_LOG"]:
                return None
            st.last_log = t
            base.update({"status": "clutter", "accept": False})
            return Out(base, False, None)
        try:
            ins, outs = box_motion(list(st.greys), box_now, W, H)
            n_prev = self.visits.recur(cam, ctr, t)
            why = []
            if peak < c["MIN_PEAK"]:
                why.append("peak")
            if ins is not None and ins < c["MOTION_MIN"] and peak < c["MOTION_PEAK_OK"]:
                why.append("still")
            if n_prev >= c["STATIC_N"] and peak < c["STATIC_PEAK_OK"]:
                why.append("spot")
            feats = {"ok": not why, "why": why, "peak": round(peak, 3), "motion": None if ins is None else round(ins, 2),
                     "bg": None if outs is None else round(outs, 2), "recur": n_prev}
        except Exception as e:                        # a feature failure must not cost the log record; unproven = not accepted
            feats = {"ok": None, "why": ["feature_error"], "err": str(e)[:60]}
        base["status"] = "seen"
        base.update(feats)
        if feats["ok"]:
            if t - st.last_accept < c["COOL_ACCEPT"]:
                return None                           # the visit goes on, nothing new to report
            st.last_accept = t
            st.last_log = t
            self._note(cam, ctr, t, peak)
            base["accept"] = True
            pre = next((fr for fr in st.ring if t - fr[0] >= c["PRE_MIN_S"]), None)
            return Out(base, True, pre)
        if t - st.last_log < c["COOL_LOG"]:
            return None
        st.last_log = t
        self._note(cam, ctr, t, peak)
        base["accept"] = False
        return Out(base, False, None)

    def _note(self, cam, ctr, t, peak):
        try:
            self.visits.note(cam, ctr, t, peak)
        except Exception:
            pass
