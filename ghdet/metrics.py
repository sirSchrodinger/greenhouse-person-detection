"""Threshold-free comparison of detectors on human-labelled frames.

Each frame has a label (positive / negative) and, per model, one score: the model's best person
score in that frame. The functions here answer "is model B better than model A?" without letting a
threshold, a lucky seed or a pile of near-identical frames decide.

- auc_w            Mann-Whitney AUC with ties counted half, optionally weighted.
- iso_fp           recall at a fixed false-positive RATE (2 %, 5 %, 10 %): each model gets its own
                   threshold, the one that lets through that share of the negatives. A fixed
                   threshold (0.50 for both) mostly measures calibration: two of our models swung
                   -12 / +10 / +12 frames at 0.50 and +-2 at equal FP.
- cluster_key,     near-duplicate clusters (camera, box position on an 80 px grid, box height); each
  cluster_weights  frame weighs 1/n of its (cluster, label) group, so one crate photographed 242
                   times counts once.
- positive_groups  how many distinct (day, 2-hour block) groups the positives come from. Put it in
                   the first line of every report: three groups cannot rank models.
- seed_rule        a candidate is better only if its mean gain over the reference exceeds the spread
                   between its own seeds (and the reference's). Three seeds, never two: our second
                   seed once made a recipe look promising and the third reversed it.
- paired_flips     frames a candidate fixes minus frames it breaks, at each model's own iso-FP
                   threshold, pairing runs that share a seed.
- bootstrap_diff   bootstrap of the AUC difference, by frame (class-stratified) or by (day, block).
"""
import collections

import numpy as np

TARGETS = (0.02, 0.05, 0.10)


def auc_w(s, y, w=None):
    """Weighted Mann-Whitney AUC; ties between a positive and a negative count half."""
    s = np.asarray(s, dtype=float)
    y = np.asarray(y).astype(int)
    w = np.ones(len(s)) if w is None else np.asarray(w, dtype=float)
    o = np.argsort(s, kind="mergesort")
    s, y, w = s[o], y[o], w[o]
    wp = w * (y == 1)
    wn = w * (y == 0)
    _, _ix, inv = np.unique(s, return_index=True, return_inverse=True)
    gp = np.bincount(inv, wp)
    gn = np.bincount(inv, wn)
    below = np.cumsum(gn) - gn          # weight of negatives strictly below each score group
    return (gp * (below + 0.5 * gn)).sum() / (wp.sum() * wn.sum())


def iso_fp_threshold(s, y, target):
    """The threshold that lets exactly round(target * n_neg) negatives through (ties aside)."""
    s = np.asarray(s, dtype=float)
    y = np.asarray(y).astype(int)
    neg = np.sort(s[y == 0])[::-1]
    kk = int(round(target * len(neg)))
    return (neg[kk - 1] + 1e-6) if kk > 0 else 1.01


def iso_fp(s, y, w=None, targets=TARGETS):
    """[(recall, fp_rate, threshold)] per target false-positive rate.
    Unweighted: the threshold sits just above the round(target * n_neg)-th highest negative, so
    one negative fewer than that passes. Weighted: the lowest threshold whose weighted FP rate stays
    <= target. With unit weights the two differ by at most one negative; both are <= target.
    (Kept as they were measured; the reports label the columns "FP <= x%".)"""
    s = np.asarray(s, dtype=float)
    y = np.asarray(y).astype(int)
    out = []
    if w is None:
        for h in targets:
            th = iso_fp_threshold(s, y, h)
            out.append((((s >= th) & (y == 1)).sum() / max(1, y.sum()),
                        ((s >= th) & (y == 0)).sum() / max(1, (y == 0).sum()), th))
        return out
    w = np.asarray(w, dtype=float)
    ns = s[y == 0]
    nw = w[y == 0] / w[y == 0].sum()
    o = np.argsort(-ns)
    ns, nw = ns[o], nw[o]
    cum = np.cumsum(nw)
    pw, psc = w[y == 1], s[y == 1]
    for h in targets:
        k = np.searchsorted(cum, h + 1e-12, side="right")     # the first k negatives (highest scores) may pass
        th = (ns[k] + 1e-6) if k < len(ns) else -1.0
        out.append(((pw * (psc >= th)).sum() / pw.sum(),
                    (w[y == 0] * (s[y == 0] >= th)).sum() / w[y == 0].sum(), th))
    return out


def cluster_key(row, grid=80):
    """Near-duplicate cluster of a labelled frame: (camera, box centre on a grid, box height on the
    grid) when the label has a box, else (camera, day, 10-minute slot)."""
    b = row.get("box")
    if not b:
        return (row["cam"], row["day"], row["sec"] // 600)
    return (row["cam"], int(((b[0] + b[2]) / 2) // grid), int(((b[1] + b[3]) / 2) // grid),
            int(round((b[3] - b[1]) / grid)))


def cluster_weights(rows, y):
    """1 / size of the frame's (cluster, label) group."""
    g = collections.Counter((cluster_key(r), int(t)) for r, t in zip(rows, y))
    return np.array([1.0 / g[(cluster_key(r), int(t))] for r, t in zip(rows, y)])


def positive_groups(rows, y, block_s=7200):
    """Number of distinct (day, block) groups that contain at least one positive."""
    return len({(r["day"], r["sec"] // block_s) for r, t in zip(rows, y) if t})


def seed_rule(ref_vals, cand_vals):
    """(gain, spread, worst_candidate_minus_ref, verdict) for one metric.
    spread = max - min over the candidate's seeds, and over the reference's if it has several."""
    ref_vals = list(ref_vals)
    cand_vals = list(cand_vals)
    spread = max(cand_vals) - min(cand_vals)
    if len(ref_vals) > 1:
        spread = max(spread, max(ref_vals) - min(ref_vals))
    ref = float(np.mean(ref_vals))
    gain = float(np.mean(cand_vals)) - ref
    verdict = "gain > spread" if gain > spread else "no gain (<= spread)"
    return gain, spread, min(cand_vals) - ref, verdict


def paired_flips(sa, sb, y, target=0.02):
    """Frames model B gets right that A got wrong (fixed) and the reverse (broken), each model at its
    own iso-FP threshold (target None = fixed threshold 0.5). Returns dict with counts by class."""
    sa, sb = np.asarray(sa, dtype=float), np.asarray(sb, dtype=float)
    y = np.asarray(y).astype(bool)
    if target is None:
        ta = tb = 0.5
    else:
        ta, tb = iso_fp_threshold(sa, y, target), iso_fp_threshold(sb, y, target)
    ca, cb = (sa >= ta) == y, (sb >= tb) == y
    fixed, broken = ~ca & cb, ca & ~cb
    return {"fixed": int(fixed.sum()), "fixed_pos": int((fixed & y).sum()), "fixed_neg": int((fixed & ~y).sum()),
            "broken": int(broken.sum()), "broken_pos": int((broken & y).sum()), "broken_neg": int((broken & ~y).sum()),
            "net": int(fixed.sum() - broken.sum())}


def bootstrap_diff(rows, y, w, scores, ref, cand, B=2000, seed=12345, by_block=False, weighted=False, block_s=7200):
    """Bootstrap of mean AUC(cand models) - mean AUC(ref models).
    by_block: resample whole (day, block) groups; else resample positives and negatives separately.
    Returns (median, lo95, hi95, P(diff > 0), P(diff > candidate seed spread), n_valid, n_skipped)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    ww = np.asarray(w, dtype=float) if weighted else np.ones(len(y))
    if by_block:
        groups = collections.defaultdict(list)
        for i, r in enumerate(rows):
            groups[(r["day"], r["sec"] // block_s)].append(i)
        gl = [np.array(v) for v in groups.values()]
    else:
        ip, ineg = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    diffs, spreads, skipped = [], [], 0
    for _ in range(B):
        if by_block:
            idx = np.concatenate([gl[k] for k in rng.integers(0, len(gl), len(gl))])
        else:
            idx = np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))])
        yy = y[idx]
        if yy.sum() < 2 or (1 - yy).sum() < 10:
            skipped += 1
            continue
        A = {m: auc_w(np.asarray(scores[m])[idx], yy, ww[idx]) for m in list(ref) + list(cand)}
        av = [A[m] for m in cand]
        diffs.append(np.mean(av) - np.mean([A[m] for m in ref]))
        spreads.append(max(av) - min(av))
    diffs, spreads = np.array(diffs), np.array(spreads)
    lo, md, hi = np.percentile(diffs, [2.5, 50, 97.5])
    return md, lo, hi, float((diffs > 0).mean()), float((diffs > spreads).mean()), len(diffs), skipped
