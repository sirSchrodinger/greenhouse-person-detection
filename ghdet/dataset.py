#!/usr/bin/env python3
"""Teacher records -> leak-free train / val / test split for the student.

Input: the JSON lines written by `detect_batch --coco` (the COCO teacher, D-FINE-X, run over the whole
archive), optionally human labels and a list of broken frames. Output: train.jsonl, val.jsonl,
test.jsonl and clutter.json in --out.

What it does, in order:

1. Static clutter. A teacher box that keeps coming back in the same place (same camera, class,
   position cell and size cell) on many frames and several different days is a thing that lives
   there: a bucket, a tarp, a parked car, a house. Its cells are written to clutter.json. Boxes in
   those cells are NOT taught as objects, but the frame stays in training, so the student learns
   that spot as background (the hard negatives).
2. Split by time block, not by frame. The unit is (day, N-hour block); blocks are spread over the
   three parts with a per-day shift so every part gets day and night blocks. Frames within
   --guard-min of a block edge are dropped, so two frames in different parts are always at least
   that far apart in time. All cameras of one block go to the same part, so simultaneous views of
   the same person do not leak either. Splitting frame by frame was our first mistake: 48 % of the
   old validation frames shared a scene with training.
3. Pseudo-labels. A teacher box >= --pos-* is taught; a box between --neg-* and --pos-* makes the
   frame ambiguous and the frame is dropped (not taught as negative). For frames the camera's own
   person alarm fired on, the person threshold is --alarm-pos (lower), because those frames are
   positive far more often.
4. Human labels (yes / many / no per frame and class) override the teacher, with two gates:
   - "no" but the teacher is confident (> --conflict) -> the frame is dropped. We looked at these:
     they are genuinely ambiguous, and teaching them as background made one model worse than its
     predecessor.
   - "yes" but there is no box of that class to teach -> dropped (it used to be taught as negative).
   Near-duplicates: in training, at most --cluster-cap labelled frames per near-duplicate cluster
   (camera, box position on an 80 px grid, box height) carry the human label; the rest fall back to
   the teacher path, and are dropped if the teacher contradicts the human. One crate in one corner
   was 242 frames of a 1000-frame label batch.
5. Balance: negatives are sampled to --neg-ratio x positives, hard negatives (frames that had a
   clutter box or a human "no") first.
6. Leak audit: the smallest time gap between two frames of different parts on the same camera and
   day is printed; it must be >= the guard band.

Every count that decides what goes in is printed (how many human labels made it into training, how
many frames each gate dropped). A label set that silently never reaches training is a failure mode
we hit once.
"""
import argparse
import collections
import json
import os
import random

import numpy as np

from ghdet.records import nms, read_jsonl, seconds_of_day, write_jsonl

POS_LABELS = ("yes", "many")
NEG_LABEL = "no"


def clutter_cell(cam, cls, box, W, H):
    """(camera, class, cx, cy on a 40-grid, w, h on a 20-grid) of a box, normalised by the frame size."""
    cx = ((box[0] + box[2]) / 2) / W
    cy = ((box[1] + box[3]) / 2) / H
    w = (box[2] - box[0]) / W
    h = (box[3] - box[1]) / H
    return (cam, cls, int(cx * 40), int(cy * 40), int(w * 20), int(h * 20))


def find_clutter(recs, min_frames=25, min_days=3, min_score=0.25):
    """Cells whose teacher boxes recur on >= min_frames frames over >= min_days days."""
    count = collections.Counter()
    days = collections.defaultdict(set)
    for d in recs:
        W, H, c, g = d["W"], d["H"], d["cam"], d["day"]
        for cls, key in (("p", "pb"), ("v", "vb")):
            for b in d.get(key) or []:
                if b[4] < min_score:
                    continue
                k = clutter_cell(c, cls, b, W, H)
                count[k] += 1
                days[k].add(g)
    cells = {k for k, n in count.items() if n >= min_frames and len(days[k]) >= min_days}
    return cells, count, days


class BlockSplit(object):
    """(day, block) -> part. Day index shifts the block pattern so every part gets every hour."""

    def __init__(self, days, block_hours=2, guard_min=5.0, period=10, test_slots=2, val_slots=1):
        self.didx = {g: i for i, g in enumerate(sorted(days))}
        self.bs = block_hours * 3600
        self.guard = guard_min * 60
        self.period, self.test_slots, self.val_slots = period, test_slots, val_slots

    def block(self, sec):
        return sec // self.bs

    def in_guard(self, sec):
        b = sec // self.bs
        within = sec - b * self.bs
        return within < self.guard or (self.bs - within) < self.guard

    def part(self, day, block):
        m = (int(block) + self.didx[day]) % self.period
        if m < self.test_slots:
            return "test"
        return "val" if m < self.test_slots + self.val_slots else "train"


def load_human_labels(path, frames_known=None):
    """path -> (label, cls) and path -> raw row, from a JSON-lines file of
    {"path": ..., "label": "yes"|"many"|"no", "cls": 0|1, "box": [x1, y1, x2, y2] (optional)}.
    Other label values (skip, unsure, ...) are ignored."""
    lab, raw = {}, {}
    for r in read_jsonl(path):
        v = r.get("label")
        if v not in POS_LABELS + (NEG_LABEL,):
            continue
        p = r["path"]
        if frames_known is not None and p not in frames_known:
            continue
        lab[p] = (v, int(r.get("cls", 0)))
        raw[p] = r
    return lab, raw


def cluster_cap(recs, human, human_raw, split, broken, cap):
    """Training frames whose human label is used: at most `cap` per (near-duplicate cluster,
    positive/negative, class), spread evenly in time."""
    by_path = {d["path"]: d for d in recs if d["path"] in human}
    groups = collections.defaultdict(list)
    for p, (val, cls) in human.items():
        d = by_path.get(p)
        if d is None or d["_sec"] < 0 or p in broken:
            continue
        sec = d["_sec"]
        if split.in_guard(sec) or split.part(d["day"], split.block(sec)) != "train":
            continue
        b = human_raw[p].get("box")
        if not b:
            top = sorted(d.get("vb" if cls else "pb") or [], key=lambda x: -x[4])
            b = top[0][:4] if top else None
        if b:
            key = (d["cam"], int(((b[0] + b[2]) / 2) // 80), int(((b[1] + b[3]) / 2) // 80),
                   int(round((b[3] - b[1]) / 80)))
        else:
            key = (d["cam"], d["day"], sec // 600)
        groups[(key, "pos" if val in POS_LABELS else "neg", cls)].append((d["day"], sec, p))
    chosen = set()
    for _k, lst in groups.items():
        lst.sort()
        if len(lst) <= cap:
            chosen.update(x[2] for x in lst)
        else:
            ix = sorted(set(np.linspace(0, len(lst) - 1, cap).round().astype(int).tolist()))
            chosen.update(lst[i][2] for i in ix)
    return chosen, groups


def label_frames(recs, split, clutter, human, chosen, broken, a, stat):
    parts = {"train": [], "val": [], "test": []}
    for d in recs:
        if d["path"] in broken:
            stat["broken_dropped"] += 1
            continue
        sec = d["_sec"]
        if sec < 0:
            stat["no_time_dropped"] += 1
            continue
        if split.in_guard(sec):
            stat["guard_band_dropped"] += 1
            continue
        blk = split.block(sec)
        part = split.part(d["day"], blk)
        W, H, c = d["W"], d["H"], d["cam"]
        boxes, unsure, ambiguous, hardneg = [], [], False, 0
        tp_p = a.alarm_pos if (d.get("trigger") == a.alarm_trigger and a.alarm_pos > 0) else a.pos_person
        for cls_id, (key, tp, tn) in enumerate((("pb", tp_p, a.neg_person), ("vb", a.pos_vehicle, a.neg_vehicle))):
            cl = "p" if cls_id == 0 else "v"
            for b in nms([b for b in (d.get(key) or []) if b[4] >= tn], 0.7):
                if clutter_cell(c, cl, b, W, H) in clutter:
                    hardneg += 1
                    continue
                if b[4] >= tp:
                    boxes.append((cls_id, b))
                else:
                    ambiguous = True
                    unsure.append((cls_id, b))
        lab = human.get(d["path"])
        if lab and chosen is not None and part == "train" and d["path"] not in chosen:
            # over the cluster cap: the human label is not used, the teacher path is; but a frame the
            # teacher gets wrong by the human's account is not taught at all
            val, cls = lab
            t_boxes = [k for k in boxes if k[0] == cls]
            t_unsure = [k for k in unsure if k[0] == cls]
            if val == NEG_LABEL and t_boxes:
                stat[part + "_capped_conflict_dropped"] += 1
                continue
            if val != NEG_LABEL and not t_boxes and not t_unsure:
                stat[part + "_capped_pos_without_box_dropped"] += 1
                continue
            stat[part + "_capped_teacher_path"] += 1
            lab = None
        if lab:
            val, cls = lab
            if val == NEG_LABEL:
                clash = [k for k in (boxes + unsure) if k[0] == cls and k[1][4] > a.conflict]
                if clash:
                    stat[part + "_human_conflict_dropped"] += 1
                    continue
                boxes = [k for k in boxes if k[0] != cls]
                unsure = [k for k in unsure if k[0] != cls]
                hardneg += 1
            else:
                boxes += [k for k in unsure if k[0] == cls]
                unsure = [k for k in unsure if k[0] != cls]
                if not [k for k in boxes if k[0] == cls]:
                    stat[part + "_human_pos_without_box_dropped"] += 1
                    continue
            ambiguous = bool(unsure)
            stat[part + "_human_" + val] += 1
        if ambiguous:
            stat[part + "_ambiguous_dropped"] += 1
            continue
        r = {"path": d["path"], "cam": c, "day": d["day"], "trigger": d.get("trigger"), "sec": sec,
             "block": int(blk), "W": W, "H": H, "hard_neg": hardneg, "human": 1 if lab else 0,
             "boxes": [[cid, round(b[0], 1), round(b[1], 1), round(b[2], 1), round(b[3], 1), round(b[4], 3)]
                       for cid, b in boxes]}
        parts[part].append(r)
        stat[part + ("_pos" if boxes else "_neg")] += 1
        if hardneg:
            stat[part + "_hardneg"] += 1
    return parts


def balance(rows, ratio, rng, human_first=True, cap=None):
    """All positives + ratio x as many negatives, hard ones (hard_neg > 0) first."""
    pos = [r for r in rows if r["boxes"]]
    neg = [r for r in rows if not r["boxes"]]
    hard = [r for r in neg if r["hard_neg"] > 0]
    easy = [r for r in neg if r["hard_neg"] == 0]
    rng.shuffle(hard)
    rng.shuffle(easy)
    if human_first:
        hard.sort(key=lambda r: -r.get("human", 0))     # stable: human-labelled hard negatives first
    target = int(len(pos) * ratio)
    take = hard[:target]
    n_hard = len(take)
    if len(take) < target:
        take += easy[:target - len(take)]
    out = pos + take
    rng.shuffle(out)
    if cap:
        out = out[:cap]
    return out, len(pos), n_hard, len(take) - n_hard


def leak_audit(parts):
    """Smallest time gap (s) between two frames of different parts on the same camera and day."""
    idx = collections.defaultdict(list)
    for name, rows in parts.items():
        for r in rows:
            idx[(r["cam"], r["day"])].append((r["sec"], name))
    best, example = 10 ** 9, None
    for k, v in idx.items():
        v.sort()
        for i in range(len(v) - 1):
            if v[i][1] != v[i + 1][1]:
                dt = v[i + 1][0] - v[i][0]
                if dt < best:
                    best, example = dt, (k, v[i], v[i + 1])
    return best, example


def build(a):
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    recs = read_jsonl(a.teacher)
    for d in recs:
        d["_sec"] = seconds_of_day(d.get("time"))
    print("frames", len(recs), flush=True)

    clutter, count, _days = find_clutter(recs, a.clutter_frames, a.clutter_days, a.clutter_score)
    covered, total = sum(count[k] for k in clutter), sum(count.values())
    print("clutter cells %d / %d, covering %d / %d boxes" % (len(clutter), len(count), covered, total), flush=True)
    with open(os.path.join(a.out, "clutter.json"), "w") as f:
        json.dump(sorted([list(k) + [count[k], len(_days[k])] for k in clutter], key=lambda r: -r[6]), f)

    split = BlockSplit({d["day"] for d in recs}, a.block_hours, a.guard_min)
    broken = set()
    if a.broken:
        with open(a.broken) as f:
            broken = set(json.load(f))
        print("broken frames excluded: %d" % len(broken), flush=True)

    human, human_raw = {}, {}
    if a.labels:
        human, human_raw = load_human_labels(a.labels)
        print("human labels: %d frames (yes/many %d, no %d)" % (
            len(human), sum(1 for v, _ in human.values() if v in POS_LABELS),
            sum(1 for v, _ in human.values() if v == NEG_LABEL)), flush=True)

    chosen = None
    if a.cluster_cap > 0 and human:
        chosen, groups = cluster_cap(recs, human, human_raw, split, broken, a.cluster_cap)
        print("cluster cap: %d labelled training frames in %d clusters, cap %d -> %d used" % (
            sum(len(v) for v in groups.values()), len(groups), a.cluster_cap, len(chosen)), flush=True)

    stat = collections.Counter()
    parts = label_frames(recs, split, clutter, human, chosen, broken, a, stat)
    print(dict(stat), flush=True)
    taught = collections.Counter((p, "pos" if r["boxes"] else "neg") for p, rows in parts.items() for r in rows if r["human"])
    print("frames taught with a human label (before balancing):", dict(taught), flush=True)

    tr, p1, h1, e1 = balance(parts["train"], a.neg_ratio, rng, a.human_first)
    print("train: %d pos + %d neg (%d hard / %d easy) = %d" % (p1, h1 + e1, h1, e1, len(tr)), flush=True)
    va, p2, _h2, _e2 = balance(parts["val"], 2.0, rng, a.human_first, cap=a.val_cap)
    print("val:   %d pos, %d frames kept" % (p2, len(va)), flush=True)
    te = parts["test"]
    out = {"train": tr, "val": va, "test": te}
    for name, rows in out.items():
        write_jsonl(os.path.join(a.out, name + ".jsonl"), rows)
        nb = sum(len(r["boxes"]) for r in rows)
        npers = sum(1 for r in rows for b in r["boxes"] if b[0] == 0)
        print("%-6s frames %6d boxes %6d (person %5d / vehicle %5d) positive frames %5d" % (
            name, len(rows), nb, npers, nb - npers, sum(1 for r in rows if r["boxes"])))
    gap, example = leak_audit(out)
    print("\nleak audit: smallest gap between parts (same camera and day) = %s s, example %s" % (gap, example))
    print("guard band = %g s; the gap must be at least that" % split.guard)
    return out, gap, stat


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--teacher", required=True, help="teacher records (JSON lines from detect_batch --coco)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--labels", default="", help="human labels, JSON lines (optional)")
    ap.add_argument("--broken", default="", help="JSON list of frame paths to exclude (tearing, decode errors)")
    ap.add_argument("--pos-person", type=float, default=0.60)
    ap.add_argument("--neg-person", type=float, default=0.30)
    ap.add_argument("--pos-vehicle", type=float, default=0.60)
    ap.add_argument("--neg-vehicle", type=float, default=0.30)
    ap.add_argument("--alarm-pos", type=float, default=0.35, help="person threshold on alarm frames (0 = off)")
    ap.add_argument("--alarm-trigger", default="person_alarm", help="trigger value of camera person-alarm frames")
    ap.add_argument("--clutter-frames", type=int, default=25)
    ap.add_argument("--clutter-days", type=int, default=3)
    ap.add_argument("--clutter-score", type=float, default=0.25)
    ap.add_argument("--block-hours", type=int, default=2)
    ap.add_argument("--guard-min", type=float, default=5.0)
    ap.add_argument("--neg-ratio", type=float, default=2.0)
    ap.add_argument("--val-cap", type=int, default=2500)
    ap.add_argument("--conflict", type=float, default=0.60,
                    help="human 'no' but teacher above this -> drop the frame")
    ap.add_argument("--cluster-cap", type=int, default=3)
    ap.add_argument("--human-first", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args(argv)
    build(a)


if __name__ == "__main__":
    main()
