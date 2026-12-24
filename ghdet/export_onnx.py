#!/usr/bin/env python3
"""Trained two-class D-FINE checkpoint -> ONNX, then checked against PyTorch on random input.

Contract of the exported file (different from a YOLO export, so it does not drop into YOLO code):
    input   pixel_values  float32 [N, 3, 640, 640], 0..1, the whole frame resized (no letterbox)
    output  logits        float32 [N, Q, 2]  -> apply a sigmoid; 0 = person, 1 = vehicle
            pred_boxes    float32 [N, Q, 4]  -> cx, cy, w, h normalised 0..1 (multiply by the frame's W, H)

    python -m ghdet.export_onnx --ckpt runs/m_s0/ep5 --out student.onnx
"""
import argparse
import os


def compare(torch_scores, torch_boxes, onnx_scores, onnx_boxes):
    """Largest score and box difference over a batch, each PyTorch query against the ONNX query with the nearest box.

    Row by row is too strict: the decoder keeps the top-Q queries sorted by score, and on random input many scores are
    nearly equal, so a rounding difference swaps two rows and a correct export looks broken.
    """
    import numpy as np
    ds = db = 0.0
    for ts, tb, os_, ob in zip(torch_scores, torch_boxes, onnx_scores, onnx_boxes):
        d = np.abs(tb[:, None] - ob[None]).max(-1)
        j = d.argmin(1)
        ds, db = max(ds, float(np.abs(ts - os_[j]).max())), max(db, float(d.min(1).max()))
    return ds, db


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args(argv)

    import numpy as np
    import onnxruntime as ort
    import torch
    from transformers import AutoModelForObjectDetection

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            o = self.m(pixel_values=pixel_values)
            return o.logits, o.pred_boxes

    m = AutoModelForObjectDetection.from_pretrained(a.ckpt).eval()
    print("classes:", m.config.id2label)
    w = Wrap(m).eval()
    x = torch.randn(1, 3, 640, 640)
    torch.onnx.export(w, (x,), a.out, opset_version=a.opset, input_names=["pixel_values"],
                      output_names=["logits", "pred_boxes"],
                      dynamic_axes={"pixel_values": {0: "N"}, "logits": {0: "N"}, "pred_boxes": {0: "N"}},
                      dynamo=False)
    print("written", a.out, "%.1f MB" % (os.path.getsize(a.out) / 1e6))

    s = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    xx = torch.rand(2, 3, 640, 640)
    with torch.no_grad():
        tl, tb = w(xx)
    ol, ob = s.run(None, {"pixel_values": xx.numpy()})
    ds, db = compare(torch.sigmoid(tl).numpy(), tb.numpy(), 1 / (1 + np.exp(-ol)), ob)
    print("ONNX vs PyTorch, queries matched by box: max |score diff| %.3e, max |box diff| %.3e" % (ds, db))
    if ds >= 1e-3 or db >= 1e-3:
        raise SystemExit("score or box difference >= 1e-3: inspect before deploying")


if __name__ == "__main__":
    main()
