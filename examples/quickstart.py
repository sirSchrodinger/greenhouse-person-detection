"""Short tour on a CPU with made-up data. No model, no footage and no GPU needed.

    python -m examples.quickstart [--out /tmp/ghdet_demo]

Part 1 draws 90 seconds of a pretend greenhouse camera (a bucket, a flash of light, a person walking through) and runs
them through the real service loop and temporal gate (ghdet.serve). It writes the events and a chart, gate.svg.
Part 2 makes up scores for two models and compares them with ghdet.evaluate, once at a fixed threshold and once at equal
false-positive rate.

The trained weights are not published, so in part 1 a stand-in plays the detector: its scores are written down in this
file (SCENES). The bucket's 0.50-0.60 is the range such objects get from the real model; the rest is invented. The
decisions about those scores are made by the same gate code the README describes.
"""
import argparse
import base64
import json
import os
import shutil

import cv2
import numpy as np

from ghdet import evaluate
from ghdet.serve.gate import Gate, Visits
from ghdet.serve.service import DirectorySource, JsonlSink, Service

W, H, FPS, SECONDS = 640, 360, 3.0, 90
T0 = 1_750_000_000                  # any UNIX time: the frames are named <unix ms>.jpg
TH = 0.5

# what the stand-in detector sees: (name, first second, last second, lowest score, highest score)
SCENES = (("bucket", 22, 38, 0.50, 0.58), ("glint", 50, 50.1, 0.71, 0.71), ("person", 64, 80, 0.62, 0.91))


def scene_at(t):
    return next((s for s in SCENES if s[1] <= t <= s[2]), None)


def box_of(name, t):
    if name == "bucket":
        return (420, 236, 458, 290)
    if name == "glint":
        return (150, 110, 186, 190)
    x = int(90 + (t - 64) * 27)     # the person walks to the right
    return (x, 150, x + 52, 292)


def background():
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (206, 214, 208)
    cv2.rectangle(img, (0, 170), (W, H), (92, 118, 138), -1)                                    # soil
    for x0 in range(-260, 900, 130):                                                            # plant rows
        cv2.fillPoly(img, [np.array([[x0, H], [x0 + 70, H], [320 + (x0 - 290) // 5, 172], [306 + (x0 - 290) // 5, 172]])],
                     (70, 132, 74))
    for r in range(60, 420, 70):                                                                # the tunnel's hoops
        cv2.ellipse(img, (320, 190), (r, int(r * 0.62)), 0, 180, 360, (170, 178, 176), 2, cv2.LINE_AA)
    cv2.rectangle(img, (424, 240), (454, 290), (60, 70, 190), -1)                               # the bucket never leaves
    cv2.ellipse(img, (439, 240), (15, 5), 0, 0, 360, (40, 46, 130), -1, cv2.LINE_AA)
    return img


def draw(t, base, rng):
    img = base.copy()
    s = scene_at(t)
    if s and s[0] == "glint":
        cv2.ellipse(img, (168, 150), (17, 40), 0, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
    if s and s[0] == "person":
        x1, y1, x2, y2 = box_of("person", t)
        cx, sw = (x1 + x2) // 2, int(11 * np.sin(t * 4))
        cv2.line(img, (cx, y1 + 80), (cx - sw, y2), (60, 44, 40), 11, cv2.LINE_AA)
        cv2.line(img, (cx, y1 + 80), (cx + sw, y2), (60, 44, 40), 11, cv2.LINE_AA)
        cv2.ellipse(img, (cx, y1 + 54), (17, 34), 0, 0, 360, (150, 84, 40), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, y1 + 13), 12, (120, 152, 198), -1, cv2.LINE_AA)
    return cv2.add(img, rng.integers(0, 6, (H, W, 1), dtype=np.uint8).repeat(3, axis=2))


class StandInDetector(object):
    """Same call as ghdet.serve.detector.OnnxDetector, but the scores come from SCENES."""
    disabled = False

    def __init__(self, times, rng):
        self.calls, self.times, self.scores = 0, times, []
        for t in times:
            s = scene_at(t)
            u = 0.0 if s is None else np.sin(np.pi * (t - s[1]) / max(s[2] - s[1], 1e-9)) if s[0] == "person" else rng.random()
            self.scores.append(rng.uniform(0.02, 0.12) if s is None else s[3] + (s[4] - s[3]) * u)

    def best_person(self, img, conf_th=0.5):
        t, p = self.times[self.calls], self.scores[self.calls]
        self.calls += 1
        s = scene_at(t)
        return ((p, box_of(s[0], t)) if s else None), []


def part_1(out):
    rng = np.random.default_rng(0)
    frames, events = os.path.join(out, "frames"), os.path.join(out, "events")
    os.makedirs(os.path.join(frames, "cam1"))
    base = background()
    times = [i / FPS for i in range(int(SECONDS * FPS))]
    for t in times:
        cv2.imwrite(os.path.join(frames, "cam1", "%d.jpg" % round((T0 + t) * 1000)), draw(t, base, rng))
    det, log = StandInDetector(times, rng), []
    svc = Service(det, Gate(["cam1"], Visits()), JsonlSink(events), mode="live", log=log.append)
    svc.run(DirectorySource(frames))

    over = sum(1 for s in det.scores if s >= TH)
    print("Part 1: %d frames, %d of them score >= %.1f" % (len(times), over, TH))
    for r in log:
        what = "NOTIFY" if r["accept"] else "ignore"
        print("  %5.1f s  %s  scores %s  reasons to ignore: %s" % (r["ts"] - T0, what, r["scores"], ", ".join(r["why"]) or "none"))
    print("  the flash at 50 s is not in the list: one frame is never enough")
    print("  notifications sent: %d (picture and record in %s)" % (svc.stats["posted"], events))
    svg = os.path.join(out, "gate.svg")
    with open(svg, "w") as f:
        f.write(chart(times, det.scores, log, base))
    print("  chart: %s" % svg)
    return svc, log


def thumb(t, base):
    x1, y1, x2, y2 = box_of(scene_at(t)[0], t)
    img = draw(t, base, np.random.default_rng(1))
    cv2.rectangle(img, (x1 - 5, y1 - 5), (x2 + 5, y2 + 5), (255, 255, 255), 6)
    cv2.rectangle(img, (x1 - 5, y1 - 5), (x2 + 5, y2 + 5), (30, 30, 30), 3)
    jpg = cv2.imencode(".jpg", cv2.resize(img, (400, 225), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
    return base64.b64encode(jpg.tobytes()).decode()


def chart(times, scores, log, base):
    """The scores over time as an SVG, with one small picture and the gate's verdict per scene."""
    INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
    colour = {"bucket": "#f47230", "glint": "#00b894", "person": "#257de0"}
    L, R, T, B = 56, 844, 216, 400
    X, Y = lambda t: L + (R - L) * t / SECONDS, lambda s: B - (B - T) * s
    sent = [r["ts"] - T0 for r in log if r["accept"]]
    ignored = next(r for r in log if not r["accept"])
    note = {"bucket": ("Bucket: ignored", {"peak": "score stays low", "still": "nothing moves"}),
            "glint": ("Flash of light: ignored", {}), "person": ("Person: one notification", {})}
    sub = {"bucket": ", ".join(note["bucket"][1][w] for w in ignored["why"]), "glint": "one frame is not enough",
           "person": "sent %.1f s after the first frame" % (sent[0] - SCENES[2][1])}
    o = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 448" font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
         '<rect width="880" height="448" fill="#ffffff"/>']
    for s in (0, 0.25, 0.5, 0.75, 1.0):
        o.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s" stroke-width="1"%s/>' % (
            L, Y(s), R, Y(s), SOFT if s == TH else GRID, ' stroke-dasharray="4 4"' if s == TH else ""))
        o.append('<text x="%d" y="%.1f" font-size="12" fill="%s" text-anchor="end">%.2f</text>' % (L - 8, Y(s) + 4, SOFT, s))
    o.append('<text x="%d" y="%.1f" font-size="12" fill="%s">threshold</text>' % (L + 4, Y(TH) - 6, SOFT))
    for t in range(0, SECONDS + 1, 15):
        o.append('<text x="%.1f" y="%d" font-size="12" fill="%s" text-anchor="middle">%d s</text>' % (X(t), B + 20, SOFT, t))
    for t, s in zip(times, scores):
        c = scene_at(t)
        o.append('<circle cx="%.1f" cy="%.1f" r="%s" fill="%s"/>' % (X(t), Y(s), 3 if c else 1.8, colour[c[0]] if c else "#b5b5b5"))
    for t in sent:
        o.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="2"/>' % (X(t), T - 6, X(t), B, INK))
        o.append('<text x="%.1f" y="%d" font-size="12" fill="%s" text-anchor="end">notification sent</text>' % (X(t) - 7, T + 6, INK))
    for name, x, t in (("bucket", 176, 30), ("glint", 400, 50), ("person", 624, 72)):
        o.append('<image x="%d" y="14" width="200" height="112" href="data:image/jpeg;base64,%s"/>' % (x, thumb(t, base)))
        o.append('<circle cx="%d" cy="144" r="5" fill="%s"/>' % (x + 6, colour[name]))
        o.append('<text x="%d" y="149" font-size="14" font-weight="600" fill="%s">%s</text>' % (x + 18, INK, note[name][0]))
        o.append('<text x="%d" y="167" font-size="12" fill="%s">%s</text>' % (x + 18, SOFT, sub[name]))
    o.append('<text x="%d" y="%d" font-size="12" fill="%s">person score per frame, 3 frames a second; made-up scene and scores, real gate code</text>' % (L, B + 40, SOFT))
    return "\n".join(o) + "\n</svg>\n"


def part_2(out):
    """The same ranking quality on two different score scales: a fixed threshold sees a big change, equal FP does not."""
    rng = np.random.default_rng(0)
    n_pos, n_neg = 200, 600
    y = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    z = {m: np.r_[rng.normal(2.6, 1, n_pos), rng.normal(0, 1, n_neg)] for m in ("old", "s0", "s1", "s2")}
    shift = {"old": 1.6, "s0": 2.6, "s1": 2.4, "s2": 2.5}                                     # the new model scores lower overall
    path = os.path.join(out, "eval")
    os.makedirs(path)
    with open(os.path.join(path, "labels.jsonl"), "w") as f:
        for i, t in enumerate(y):
            f.write(json.dumps({"path": "%d.jpg" % i, "label": "yes" if t else "no", "cam": "cam%d" % (i % 3),
                                "day": "2026-01-%02d" % (1 + i % 9), "sec": int(rng.integers(0, 86400))}) + "\n")
    args = []
    print("\nPart 2: two made-up models, %d frames with a person and %d without" % (n_pos, n_neg))
    print("  at a fixed threshold of 0.5:")
    for m in z:
        p = 1 / (1 + np.exp(-(z[m] - shift[m]) * 2))
        with open(os.path.join(path, m + ".jsonl"), "w") as f:
            f.writelines(json.dumps({"path": "%d.jpg" % i, "ps": float(v)}) + "\n" for i, v in enumerate(p))
        args.append("%s=%s" % (m, os.path.join(path, m + ".jsonl")))
        print("    %-4s finds %5.1f%% of the people, false alarms on %4.1f%% of the empty frames" % (
            m, 100 * (p[y == 1] >= TH).mean(), 100 * (p[y == 0] >= TH).mean()))
    report = os.path.join(path, "report.md")
    with open(report, "w") as f:
        evaluate.main(["--labels", os.path.join(path, "labels.jsonl"), "--scores", *args, "--compare", "old:s0,s1,s2",
                       "--subsets", "all"], out=f)
    print("  at equal false-positive rate, from ghdet.evaluate (whole report: %s):" % report)
    with open(report) as f:
        table = f.read().split("**raw**")[1].strip().split("\n\n")[0]
    print("\n".join("    " + line for line in table.splitlines()))
    print("  the gap at 0.5 was only the score scale: all four were drawn from the same distribution")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="runs/quickstart", help="emptied and written again on every run")
    a = ap.parse_args(argv)
    for d in ("frames", "events", "eval"):
        shutil.rmtree(os.path.join(a.out, d), ignore_errors=True)
    os.makedirs(a.out, exist_ok=True)
    part_1(a.out)
    part_2(a.out)


if __name__ == "__main__":
    main()
