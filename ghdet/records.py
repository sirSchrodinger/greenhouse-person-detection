"""Small shared helpers: JSON-lines files, IoU, greedy NMS, time of day.

Boxes are [x1, y1, x2, y2] in pixels of the original frame; a scored box carries the score
as a fifth element.
"""
import datetime
import json


def read_jsonl(path, skip_errors=True):
    """List of dicts. Lines with "error" (or the older "hata") set are dropped when skip_errors."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if skip_errors and (r.get("error") or r.get("hata")):
                continue
            out.append(r)
    return out


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def iou(b1, b2):
    inter = max(0., min(b1[2], b2[2]) - max(b1[0], b2[0])) * max(0., min(b1[3], b2[3]) - max(b1[1], b2[1]))
    a1 = max(0., b1[2] - b1[0]) * max(0., b1[3] - b1[1])
    a2 = max(0., b2[2] - b2[0]) * max(0., b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-9)


def nms(boxes, th=0.7):
    """Greedy NMS on [x1, y1, x2, y2, score] boxes, highest score first."""
    boxes = sorted(boxes, key=lambda x: -x[4])
    keep = []
    for b in boxes:
        if all(iou(b, k) < th for k in keep):
            keep.append(b)
    return keep


def seconds_of_day(iso_time):
    """Seconds since midnight of an ISO timestamp, or -1 when it cannot be parsed."""
    try:
        t = datetime.datetime.fromisoformat(iso_time or "")
    except (TypeError, ValueError):
        return -1
    return t.hour * 3600 + t.minute * 60 + t.second


def is_night_hour(hhmm, start=20, end=6):
    """Night by clock time ("HHMM..." string). Only a proxy: on our cameras 175 of 650 frames that the
    clock called night were actually in infrared mode, so check the picture before trusting this."""
    try:
        h = int(str(hhmm or "1200")[:2])
    except ValueError:
        h = 12
    return h < end or h >= start
