#!/usr/bin/env python3
"""Pre-resize the train and val frames to 640x640 JPEGs, once, so training is not bound by decoding.

    python -m ghdet.prepare_cache --data out/split --root /frames --cache /tmp/cache640 --workers 8

Same resize as training and detect_batch (Pillow bilinear on the whole frame, no letterbox).
"""
import argparse
import json
import os
from functools import partial
from multiprocessing import Pool

S = 640


def _one(rel, root, cache):
    from PIL import Image
    out = os.path.join(cache, rel.replace("/", "_"))
    if os.path.exists(out):
        return 0
    try:
        with Image.open(os.path.join(root, rel)) as im:
            im.convert("RGB").resize((S, S), Image.BILINEAR).save(out, quality=92)
        return 1
    except Exception:
        return -1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    os.makedirs(a.cache, exist_ok=True)
    rels = set()
    for name in ("train", "val"):
        with open(os.path.join(a.data, name + ".jsonl")) as f:
            for line in f:
                if line.strip():
                    rels.add(json.loads(line)["path"])
    rels = sorted(rels)
    print("frames to cache:", len(rels), flush=True)
    with Pool(a.workers) as p:
        res = list(p.imap_unordered(partial(_one, root=a.root, cache=a.cache), rels, chunksize=64))
    print("new %d, already there %d, failed %d" % (res.count(1), res.count(0), res.count(-1)))


if __name__ == "__main__":
    main()
