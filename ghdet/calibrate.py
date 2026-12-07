#!/usr/bin/env python3
"""Equal-false-positive score map: put a new model's scores on the old model's scale.

A deployed detector is surrounded by thresholds (day, night, high-resolution re-check, tracking
floor...). Swapping the model would mean re-tuning every one of them. Instead, map the new score
monotonically so that, on negative frames, "new >= map^-1(t)" lets through the same share of
frames as "old >= t", for every t (a quantile-quantile map on the negatives). Every threshold then
keeps its false-positive meaning and only recall changes.

Build the map from scores produced by the SAME code path the service uses (same resize, same
runtime, same precision): our first map came from training-time scores and carried a
pre-processing shift with it.

    python -m ghdet.calibrate --scores scored.jsonl --new-key new_ps --old-key old_ps --out map.json

scored.jsonl: one line per labelled frame with both models' raw scores and "label" (yes/many/no).
The script also checks the map out of sample: built on half of the negatives, the FP rate is
compared on the other half.
"""
import argparse
import bisect
import json
import random

import numpy as np


class ScoreMap(object):
    """Piecewise-linear monotone map from knots [[x, y], ...] (x increasing)."""

    def __init__(self, knots):
        self.x = [float(a) for a, _ in knots]
        self.y = [float(b) for _, b in knots]

    def __call__(self, s):
        x, y = self.x, self.y
        if s <= x[0]:
            return y[0]
        if s >= x[-1]:
            return y[-1]
        i = bisect.bisect_right(x, s) - 1
        if i >= len(x) - 1:
            return y[-1]
        x0, x1 = x[i], x[i + 1]
        if x1 <= x0:
            return y[i]
        t = (s - x0) / (x1 - x0)
        return y[i] + t * (y[i + 1] - y[i])

    def array(self, arr):
        return np.interp(arr, self.x, self.y)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["knots"])


def quantile_map(new_neg, old_neg):
    """h(s) = the old score at the same rank among the negatives as s has among the new scores.
    Above the highest new negative the map runs linearly to (1, 1). Returns (h, s_top, h(s_top))."""
    ny = sorted(old_neg)
    nv = sorted(new_neg)
    N = len(nv)

    def q(s):
        k = bisect.bisect_left(nv, s)
        return None if k >= N else ny[k]

    s_top = 0.0
    for i in range(1001):
        if q(i / 1000.0) is not None:
            s_top = i / 1000.0
    m_top = q(s_top)

    def h(s):
        if s <= s_top:
            m = q(s)
            return m if m is not None else m_top
        return m_top + (s - s_top) * (1.0 - m_top) / max(1e-9, 1.0 - s_top)
    return h, s_top, m_top


def knots_of(h, s_top, n=400):
    """Monotone knot list of h on [0, s_top] plus (1, 1)."""
    pts = [[round(i * s_top / float(n), 6), round(h(i * s_top / float(n)), 6)] for i in range(n + 1)]
    pts.append([1.0, 1.0])
    out, last = [], -1.0
    for s, m in pts:
        if out and s <= out[-1][0]:
            continue
        m = max(m, last)
        last = m
        out.append([round(s, 6), round(m, 6)])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", required=True)
    ap.add_argument("--new-key", required=True)
    ap.add_argument("--old-key", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args(argv)
    with open(a.scores) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    rows = [r for r in rows if r.get("label") in ("yes", "many", "no")]
    neg = [r for r in rows if r["label"] == "no"]
    pos = [r for r in rows if r["label"] != "no"]
    print("frames %d (pos %d / neg %d)" % (len(rows), len(pos), len(neg)))
    h, s_top, m_top = quantile_map([r[a.new_key] for r in neg], [r[a.old_key] for r in neg])
    print("highest negative: new %.4f -> old scale %.4f" % (s_top, m_top))

    def rate(rr, fn, t):
        return 100.0 * sum(1 for r in rr if fn(r) >= t) / max(1, len(rr))
    old = lambda r: r[a.old_key]
    new = lambda r: h(r[a.new_key])
    print("\n| threshold | old recall / FP | new (mapped) recall / FP |\n|---|---|---|")
    for t in (0.10, 0.30, 0.35, 0.40, 0.50, 0.55, 0.60):
        print("| %.2f | %.1f%% / %.2f%% | %.1f%% / %.2f%% |" % (t, rate(pos, old, t), rate(neg, old, t),
                                                            rate(pos, new, t), rate(neg, new, t)))
    rng = random.Random(a.seed)
    nn = list(neg)
    rng.shuffle(nn)
    A, B = nn[:len(nn) // 2], nn[len(nn) // 2:]
    hA, _, _ = quantile_map([r[a.new_key] for r in A], [r[a.old_key] for r in A])
    print("\nout of sample (map from half A of the negatives, FP measured on half B)\n\n"
          "| threshold | old FP (B) | new mapped FP (B) | difference |\n|---|---|---|---|")
    for t in (0.35, 0.40, 0.50, 0.55):
        fo = rate(B, old, t)
        fn = rate(B, lambda r: hA(r[a.new_key]), t)
        print("| %.2f | %.2f%% | %.2f%% | %+.2f points |" % (t, fo, fn, fn - fo))
    with open(a.out, "w") as f:
        json.dump({"what": "equal-FP quantile map %s -> %s" % (a.new_key, a.old_key), "negatives": len(neg),
                   "knots": knots_of(h, s_top)}, f)
    print("\nmap written:", a.out)


if __name__ == "__main__":
    main()
