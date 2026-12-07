#!/usr/bin/env python3
"""Fine-tune D-FINE-M on the split written by ghdet.dataset; two classes (0 = person, 1 = vehicle).

Weight transfer instead of a fresh head: every tensor whose shape matches is copied from the COCO
checkpoint, and the class-specific rows of the classification layers are copied from COCO's
"person" and "car" rows. The new head therefore starts where COCO already was for these two
classes, and converges much faster than a randomly initialised one.

    python -m ghdet.prepare_cache --data out/split --root /frames --cache /tmp/cache640   # optional, once
    python -m ghdet.train --data out/split --root /frames --cache /tmp/cache640 --out runs/m_s0 --seed 0

Train three seeds before believing any difference (see ghdet.metrics.seed_rule).

Limit training by epochs, not by wall-clock time: a time cap cut one of our seeds short when the GPU
was shared, and that run then looked like a worse recipe. --max-minutes exists (0 = off) for
emergencies only.

Measured memory on a 16 GB card: D-FINE-M training 5.1 GB at batch 8, D-FINE-L 7.2 GB.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np

S = 640


def log(*x):
    print(time.strftime("[%H:%M:%S]"), *x, flush=True)


def cache_name(path):
    return path.replace("/", "_")


def transfer_coco_head(coco_state, new_state, person_id, car_id):
    """Copy matching tensors; for class-indexed tensors (first dim >= 80 in COCO, 2 or 3 in ours) copy
    the person and car rows (and COCO's extra "no object" row if both have one). Returns (n_copied, surgered_keys)."""
    copied, surgered = 0, []
    for k, v in coco_state.items():
        if k not in new_state:
            continue
        if new_state[k].shape == v.shape:
            new_state[k] = v
            copied += 1
        elif v.shape[0] >= 80 and new_state[k].shape[0] in (2, 3):
            n = new_state[k].shape[0]
            rows = [person_id, car_id] + ([80] if (n == 3 and v.shape[0] > 80) else [])
            new_state[k] = v[rows[:n]].clone()
            surgered.append(k)
    return copied, surgered


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="directory with train.jsonl and val.jsonl")
    ap.add_argument("--root", required=True, help="directory the frame paths are relative to")
    ap.add_argument("--cache", default="", help="directory of 640x640 pre-resized frames (ghdet.prepare_cache)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="ustc-community/dfine-medium-coco")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--max-minutes", type=float, default=0.0, help="wall-clock cap, 0 = off (see the module note)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    import torch
    from PIL import Image, ImageEnhance
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoConfig, AutoModelForObjectDetection

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)

    class Split(Dataset):
        def __init__(self, path, train):
            with open(path) as f:
                self.rows = [json.loads(l) for l in f if l.strip()]
            self.train = train

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            r = self.rows[i]
            p = os.path.join(a.cache, cache_name(r["path"])) if a.cache else ""
            if p and os.path.exists(p):
                im = Image.open(p).convert("RGB")
            else:
                im = Image.open(os.path.join(a.root, r["path"])).convert("RGB").resize((S, S))
            W, H = r["W"], r["H"]
            bx, cl = [], []
            for b in r["boxes"]:
                cx = ((b[1] + b[3]) / 2) / W
                cy = ((b[2] + b[4]) / 2) / H
                w = (b[3] - b[1]) / W
                h = (b[4] - b[2]) / H
                if w <= 0.002 or h <= 0.002:
                    continue
                bx.append([cx, cy, w, h])
                cl.append(b[0])
            if self.train:
                if random.random() < 0.5:
                    im = im.transpose(Image.FLIP_LEFT_RIGHT)
                    bx = [[1.0 - b[0], b[1], b[2], b[3]] for b in bx]
                if random.random() < 0.5:
                    im = ImageEnhance.Brightness(im).enhance(random.uniform(0.75, 1.3))
                if random.random() < 0.3:
                    im = ImageEnhance.Contrast(im).enhance(random.uniform(0.8, 1.25))
            arr = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1)
            t = {"class_labels": torch.tensor(cl, dtype=torch.long),
                 "boxes": torch.tensor(bx, dtype=torch.float32).reshape(-1, 4)}
            return arr, t

    def collate(batch):
        return torch.stack([b[0] for b in batch]), [b[1] for b in batch]

    log("loading the COCO checkpoint")
    coco = AutoModelForObjectDetection.from_pretrained(a.model)
    id2l = coco.config.id2label
    pid = [i for i, l in id2l.items() if str(l).lower() == "person"][0]
    cid = [i for i, l in id2l.items() if str(l).lower() == "car"][0]
    cfg = AutoConfig.from_pretrained(a.model)
    cfg.num_labels = 2
    cfg.id2label = {0: "person", 1: "vehicle"}
    cfg.label2id = {"person": 0, "vehicle": 1}
    model = AutoModelForObjectDetection.from_config(cfg)
    sd = model.state_dict()
    n_copied, surgered = transfer_coco_head(coco.state_dict(), sd, pid, cid)
    model.load_state_dict(sd)
    log("copied %d tensors, class rows copied in %d: %s" % (n_copied, len(surgered), surgered[:4]))
    del coco
    model = model.to("cuda")

    tr = Split(os.path.join(a.data, "train.jsonl"), True)
    va = Split(os.path.join(a.data, "val.jsonl"), False)
    log("train %d  val %d" % (len(tr), len(va)))
    dl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=collate,
                    pin_memory=True, drop_last=True, persistent_workers=a.workers > 0,
                    prefetch_factor=4 if a.workers else None)
    dlv = DataLoader(va, batch_size=a.bs, shuffle=False, num_workers=min(3, a.workers), collate_fn=collate)

    bb = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    opt = torch.optim.AdamW([{"params": bb, "lr": a.lr_backbone}, {"params": rest, "lr": a.lr}], weight_decay=1e-4)
    steps = (len(dl) // a.accum) * a.epochs
    warm = min(250, steps // 20)

    def lr_at(s):
        if s < warm:
            return s / max(1, warm)
        q = (s - warm) / max(1, steps - warm)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * q))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    t_start, stop, history = time.time(), False, []
    for ep in range(a.epochs):
        model.train()
        tl, nb, t0 = 0.0, 0, time.time()
        opt.zero_grad(set_to_none=True)
        for it, (x, y) in enumerate(dl):
            x = x.to("cuda", non_blocking=True).float().div_(255.0)
            y = [{k: v.to("cuda") for k, v in t.items()} for t in y]
            ok = False
            for attempt in range(4):
                try:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(pixel_values=x, labels=y)
                        loss = out.loss / a.accum
                    if not torch.isfinite(loss):
                        log("  non-finite loss, batch skipped")
                        break
                    loss.backward()
                    ok = True
                    break
                except torch.cuda.OutOfMemoryError:     # shared card: wait and retry, never kill the other job
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    log("  out of memory #%d, waiting 20 s" % (attempt + 1))
                    time.sleep(20)
            if not ok:
                opt.zero_grad(set_to_none=True)
                continue
            if (it + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
            tl += out.loss.item()
            nb += 1
            if it % 200 == 0:
                log("  ep%d it%d/%d loss %.2f  %.1f img/s  VRAM %.1f GB" % (
                    ep, it, len(dl), tl / max(1, nb), (it + 1) * a.bs / (time.time() - t0),
                    torch.cuda.max_memory_allocated() / 1e9))
            if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
                log("  wall-clock cap reached, stopping")
                stop = True
                break
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for x, y in dlv:
                x = x.to("cuda").float().div_(255.0)
                y = [{k: v.to("cuda") for k, v in t.items()} for t in y]
                try:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        o = model(pixel_values=x, labels=y)
                    if torch.isfinite(o.loss):
                        vl += o.loss.item()
                        vn += 1
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    time.sleep(10)
        history.append({"ep": ep, "train": tl / max(1, nb), "val": vl / max(1, vn)})
        log("epoch %d: train %.3f  val %.3f  (%.1f min)" % (ep, history[-1]["train"], history[-1]["val"],
                                                          (time.time() - t_start) / 60))
        d = os.path.join(a.out, "ep%d" % ep)
        model.save_pretrained(d)
        with open(os.path.join(a.out, "history.json"), "w") as f:
            json.dump(history, f)
        if stop:
            break
    best = min(history, key=lambda r: r["val"])
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"history": history, "best": best, "seed": a.seed}, f)
    log("best epoch %d (val loss %.3f) -> %s/ep%d" % (best["ep"], best["val"], a.out, best["ep"]))


if __name__ == "__main__":
    main()
