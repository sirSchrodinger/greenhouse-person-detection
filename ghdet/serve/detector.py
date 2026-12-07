"""ONNX Runtime wrapper for the exported two-class D-FINE student (see ghdet.export_onnx for the contract).

What we learned the hard way, and what this file therefore does:

- Pre-processing must match training. Training resized with Pillow (bilinear, which anti-aliases
  when shrinking); OpenCV's INTER_LINEAR does not anti-alias. Measured on 150 HD frames against the
  training-time scores: INTER_LINEAR max |score diff| 0.267 (mean 0.0104), INTER_AREA 0.181
  (mean 0.0092). So: INTER_AREA when shrinking, INTER_LINEAR when enlarging (identical there).
- The best box is chosen by the RAW score; only the reported value goes through the calibration
  map. The map is flat in the low range, so comparing mapped scores makes ties, and the first box
  wins: on 120 frames the chosen box moved in 6, by up to 132 px.
- CPU threads: ONNX Runtime's default (all cores, spinning threads) cost ~6.8 CPU-seconds per frame
  under load in our measurement; 2 threads with spinning off cost ~0.63 for 400 ms latency.
- GPU, if asked for, can fail to load (driver update, missing libraries, memory). For a live
  service, falling back to CPU with a loud warning is better than not detecting; for measurement,
  `strict=True` raises instead (a silent fallback once made a 10x slower run look like a GPU run).
- After `max_errors` consecutive inference errors the detector disables itself; the caller decides
  what to fall back to.
"""
import sys
import time

import numpy as np


class DetectorDisabled(RuntimeError):
    pass


def make_session(onnx_path, device="cpu", threads=2, spin=False, strict=False):
    import onnxruntime as ort
    if device == "cuda":
        try:
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("this onnxruntime build has no CUDA provider")
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            opts = {"device_id": 0, "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC", "use_tf32": "0"}
            s = ort.InferenceSession(onnx_path, so, providers=[("CUDAExecutionProvider", opts), "CPUExecutionProvider"])
            if "CUDAExecutionProvider" not in s.get_providers():
                raise RuntimeError("session did not bind to CUDA: %s" % s.get_providers())
            return s, "cuda"
        except Exception as e:
            if strict:
                raise
            print("[detector] CUDA provider failed (%s), falling back to CPU" % str(e)[:160], file=sys.stderr, flush=True)
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
    return ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"]), "cpu"


def preprocess(img_bgr, size=640, pre_shrink=None):
    """BGR uint8 frame -> [1, 3, size, size] float32 RGB 0..1, whole frame squashed (no letterbox).
    pre_shrink: first shrink so the long side is at most this many pixels (a second, coarser scale)."""
    import cv2
    a = img_bgr
    if pre_shrink:
        h, w = a.shape[:2]
        m = max(h, w)
        if m > pre_shrink:
            r = pre_shrink / float(m)
            a = cv2.resize(a, (max(1, int(round(w * r))), max(1, int(round(h * r)))), interpolation=cv2.INTER_AREA)
    h, w = a.shape[:2]
    interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR
    a = cv2.resize(a, (size, size), interpolation=interp)[:, :, ::-1].astype(np.float32)
    return np.ascontiguousarray(a.transpose(2, 0, 1))[None] / 255.0


def persons(scores, boxes, W, H, conf_th=0.5, area_th=0.0, score_map=None):
    """Person detections of one frame from raw model output.

    scores [Q, 2] (after sigmoid), boxes [Q, 4] cx, cy, w, h normalised. A query counts as a person
    only if its arg-max class is person. Returns (best, all): best = (score, box) chosen by RAW score
    with the mapped score reported, or None; all = [(score, box)] above the thresholds.
    area_th is a fraction of max(W, H)^2."""
    raw = scores[:, 0]
    is_person = np.argmax(scores, axis=1) == 0
    rep = score_map.array(raw) if score_map is not None else raw
    m2 = float(max(W, H)) ** 2
    best, best_raw, found = None, -1.0, []
    for i in np.nonzero((rep >= conf_th) & is_person)[0]:
        cx, cy, w, h = (float(v) for v in boxes[i])
        if (w * W) * (h * H) / m2 < area_th:
            continue
        box = (max(0, int((cx - w / 2) * W)), max(0, int((cy - h / 2) * H)),
               min(W - 1, int((cx + w / 2) * W)), min(H - 1, int((cy + h / 2) * H)))
        s = float(rep[i])
        found.append((s, box))
        if raw[i] > best_raw:
            best_raw = float(raw[i])
            best = (s, box)
    return best, found


class OnnxDetector(object):
    def __init__(self, onnx_path, device="cpu", threads=2, strict=False, score_map=None, max_errors=5, size=640):
        self.session, self.device = make_session(onnx_path, device, threads, strict=strict)
        names_in = [i.name for i in self.session.get_inputs()]
        names_out = [o.name for o in self.session.get_outputs()]
        if "pixel_values" not in names_in or not ("logits" in names_out and "pred_boxes" in names_out):
            raise ValueError("unexpected model signature: inputs %s, outputs %s" % (names_in, names_out))
        self.score_map, self.max_errors, self.size = score_map, max_errors, size
        self.errors, self.disabled, self.n, self.seconds = 0, False, 0, 0.0

    def run(self, img_bgr, pre_shrink=None):
        """-> (scores [Q, 2] after sigmoid, boxes [Q, 4]). Raises DetectorDisabled once disabled."""
        if self.disabled:
            raise DetectorDisabled("detector disabled after %d consecutive errors" % self.errors)
        try:
            blob = preprocess(img_bgr, self.size, pre_shrink)
            t0 = time.time()
            lg, bx = self.session.run(["logits", "pred_boxes"], {"pixel_values": blob})
            self.seconds += time.time() - t0
            self.n += 1
            self.errors = 0
        except Exception:
            self.errors += 1
            if self.errors >= self.max_errors:
                self.disabled = True
            raise
        return 1.0 / (1.0 + np.exp(-lg[0].astype(np.float64))), bx[0]

    def best_person(self, img_bgr, conf_th=0.5, area_th=0.0, pre_shrink=None):
        H, W = img_bgr.shape[:2]
        sc, bx = self.run(img_bgr, pre_shrink)
        return persons(sc, bx, W, H, conf_th, area_th, self.score_map)
