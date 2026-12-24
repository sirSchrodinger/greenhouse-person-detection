#!/usr/bin/env python3
"""Run a D-FINE model (Hugging Face transformers) over a list of frames; one JSON line per frame.

Two modes:

  --coco       a COCO-trained checkpoint, used as the TEACHER. person = the "person" class,
               vehicle = max over car / motorcycle / bus / truck (the vehicle class name is kept on
               each vehicle box). Default checkpoint: ustc-community/dfine-xlarge-coco.
  --two-class  our own student (0 = person, 1 = vehicle), e.g. a checkpoint written by ghdet.train.

Input: a JSON-lines manifest, one frame per line:
    {"path": "<relative to --root>", "cam": ..., "day": "YYYY-MM-DD", "time": "<ISO>", "trigger": ...}
Any extra keys are copied to the output. Output adds:
    W, H                  original frame size
    ps, vs                best person / vehicle score in the frame
    pb, vb                boxes [x1, y1, x2, y2, score(, vehicle class)] above --det-th, best first
Frames that cannot be read get {"error": 1}. A run that stops can be restarted: frames already in
--out are skipped.

Pre-processing is a plain resize of the whole frame to the model's input size (no letterbox),
bilinear, values 0..1: the same as in training. Runs on a CUDA GPU in float16; `--device cpu` runs in float32,
which is slow but fine for trying it on a handful of pictures.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

VEHICLE_NAMES = ("car", "motorcycle", "motorbike", "bus", "truck")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default="", help="directory the manifest paths are relative to")
    ap.add_argument("--out", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--coco", action="store_true")
    g.add_argument("--two-class", action="store_true")
    ap.add_argument("--model", default="ustc-community/dfine-xlarge-coco")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--det-th", type=float, default=0.10)
    ap.add_argument("--max-person", type=int, default=12)
    ap.add_argument("--max-vehicle", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = ap.parse_args(argv)

    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    rows, seen = [], set()
    with open(a.manifest) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["path"] not in seen:
                    seen.add(r["path"])
                    rows.append(r)
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["path"])
                except (ValueError, KeyError):
                    pass
        log("resume: %d frames already written" % len(done))
    todo = [r for r in rows if r["path"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    log("frames to run: %d" % len(todo))
    if not todo:
        return

    dtype = torch.float16 if a.device == "cuda" else torch.float32
    try:
        proc = AutoImageProcessor.from_pretrained(a.model)
        SH, SW = int(proc.size["height"]), int(proc.size["width"])
    except Exception:
        SH, SW = 640, 640
    model = AutoModelForObjectDetection.from_pretrained(a.model, dtype=dtype).to(a.device).eval()
    if a.coco:
        id2l = model.config.id2label
        pid = [i for i, l in id2l.items() if str(l).lower() == "person"]
        vmap = {i: ("motorcycle" if str(l).lower() == "motorbike" else str(l).lower())
                for i, l in id2l.items() if str(l).lower() in VEHICLE_NAMES}
        assert len(pid) == 1 and vmap, (pid, vmap)
        pid, vid = pid[0], sorted(vmap)
    else:
        pid, vid, vmap = 0, [1], None
    vid_t = torch.tensor(vid, device=a.device)
    log("model %s input %dx%d person=%s vehicle=%s" % (a.model, SH, SW, pid, vid))

    class Frames(Dataset):
        def __len__(self):
            return len(todo)

        def __getitem__(self, i):
            p = os.path.join(a.root, todo[i]["path"])
            try:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                    arr = np.asarray(im.resize((SW, SH), Image.BILINEAR), dtype=np.uint8)
                return i, torch.from_numpy(arr.copy()).permute(2, 0, 1), h, w, 0
            except Exception:
                return i, torch.zeros(3, SH, SW, dtype=torch.uint8), 0, 0, 1

    dl = DataLoader(Frames(), batch_size=a.bs, num_workers=a.workers, shuffle=False, pin_memory=a.device == "cuda",
                    prefetch_factor=4 if a.workers else None)
    fo = open(a.out, "a", buffering=1 << 20)
    n, t0, last = 0, time.time(), time.time()
    for idx, x, hh, ww, err in dl:
        x = x.to(a.device, non_blocking=True).to(dtype).div_(255.0)
        while True:
            try:
                with torch.no_grad():
                    o = model(pixel_values=x)
                break
            except torch.cuda.OutOfMemoryError:       # the card may be shared: wait, do not die
                torch.cuda.empty_cache()
                log("out of GPU memory, waiting 30 s")
                time.sleep(30)
        sc = o.logits.sigmoid()
        bx = o.pred_boxes.float().cpu().numpy()
        ps = sc[:, :, pid].float().cpu().numpy()
        vs, vcls = sc[:, :, vid_t].float().max(-1)
        vs, vcls = vs.cpu().numpy(), vcls.cpu().numpy()
        for b in range(len(idx)):
            r = dict(todo[int(idx[b])])
            if int(err[b]):
                r["error"] = 1
                fo.write(json.dumps(r) + "\n")
                continue
            H, W = int(hh[b]), int(ww[b])
            cx, cy, bw, bh = bx[b, :, 0] * W, bx[b, :, 1] * H, bx[b, :, 2] * W, bx[b, :, 3] * H
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2

            def pack(s, m, cls=None):
                k = np.nonzero(s >= a.det_th)[0]
                if len(k) == 0:
                    return []
                k = k[np.argsort(-s[k])][:m]
                out = []
                for q in k:
                    box = [round(float(x1[q]), 1), round(float(y1[q]), 1), round(float(x2[q]), 1),
                           round(float(y2[q]), 1), round(float(s[q]), 4)]
                    if cls is not None and vmap:
                        box.append(vmap[vid[int(cls[q])]])
                    out.append(box)
                return out
            r.update({"W": W, "H": H, "ps": round(float(ps[b].max()), 4), "vs": round(float(vs[b].max()), 4),
                      "pb": pack(ps[b], a.max_person), "vb": pack(vs[b], a.max_vehicle, vcls[b])})
            fo.write(json.dumps(r) + "\n")
            n += 1
        if time.time() - last > 60:
            fo.flush()
            rate = n / (time.time() - t0)
            log("%d/%d  %.1f frames/s" % (n, len(todo), rate))
            last = time.time()
    fo.close()
    log("done: %d frames in %.0f s" % (n, time.time() - t0))


if __name__ == "__main__":
    sys.exit(main())
