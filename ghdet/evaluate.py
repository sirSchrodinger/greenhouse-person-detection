#!/usr/bin/env python3
"""Comparison tables for scored models on a human-labelled evaluation set (Markdown to stdout).

    python -m ghdet.evaluate --labels eval_labels.jsonl \
        --scores old=scores/old.jsonl A0=scores/a0.jsonl A1=scores/a1.jsonl A2=scores/a2.jsonl \
        --compare old:A0,A1,A2 [--bootstrap]

--labels: JSON lines {"path", "label": "yes"|"many"|"no", "cam", "day", "time" (ISO) or "sec",
          "box" (optional, for near-duplicate clusters), "part" (optional, e.g. "test")}
--scores: name=file, JSON lines {"path", "ps"} (as written by detect_batch); frames missing from any
          model are left out for all models, so every model is scored on the same frames.
--compare REF[,REF...]:CAND[,CAND...]; the candidates should be seeds of one recipe.

Per subset the report gives: n, positives, near-duplicate clusters, the number of (day, block)
groups that contain positives; AUC and recall at 2/5/10 % FP, raw and cluster-balanced; the
seed rule per comparison; paired flips (same seed index paired) at iso-FP 2 % and 5 %.
"""
import argparse
import sys

import numpy as np

from ghdet import metrics as M
from ghdet.records import read_jsonl, seconds_of_day

POS = ("yes", "many")
NEG = ("no",)


def load_scores(spec):
    name, _, path = spec.partition("=")
    return name, {r["path"]: float(r.get("ps", 0.0)) for r in read_jsonl(path)}


def prepare(labels, scores, models, subset=None):
    rows = [r for r in labels if r["label"] in POS + NEG and (subset is None or r.get("part") == subset)
            and all(r["path"] in scores[m] for m in models)]
    y = np.array([1 if r["label"] in POS else 0 for r in rows])
    S = {m: np.array([scores[m][r["path"]] for r in rows]) for m in models}
    return rows, y, S


def report(rows, y, S, models, groups, title, out):
    w = M.cluster_weights(rows, y)
    ncp = len({M.cluster_key(r) for r, t in zip(rows, y) if t})
    ncn = len({M.cluster_key(r) for r, t in zip(rows, y) if not t})
    out.write("\n### %s: n=%d (pos %d / neg %d), clusters pos %d / neg %d, (day, block) groups with positives: %d\n"
              % (title, len(y), y.sum(), (1 - y).sum(), ncp, ncn, M.positive_groups(rows, y)))
    res = {}
    for mode in ("raw", "cluster-balanced"):
        ww = None if mode == "raw" else w
        out.write("\n**%s**\n\n| model | AUC | rec @FP<=2%% | rec @FP<=5%% | rec @FP<=10%% |\n|---|---|---|---|---|\n" % mode)
        for m in models:
            a = M.auc_w(S[m], y, ww)
            iso = M.iso_fp(S[m], y, ww)
            res[(mode, m)] = [a] + [x[0] for x in iso]
            out.write("| %s | %.4f | %s |\n" % (m, a, " | ".join(
                "%.1f%% (FP %.1f%%, t%.2f)" % (100 * r_, 100 * f_, t_) for r_, f_, t_ in iso)))
        if groups:
            out.write("\n| comparison | metric | ref | cand mean | gain | seed spread | worst cand - ref | verdict |\n"
                      "|---|---|---|---|---|---|---|---|\n")
            for ref, cand in groups:
                for mi, mname in enumerate(("AUC", "rec@FP<=2%", "rec@FP<=5%", "rec@FP<=10%")):
                    rv = [res[(mode, m)][mi] for m in ref]
                    cv = [res[(mode, m)][mi] for m in cand]
                    gain, spread, worst, verdict = M.seed_rule(rv, cv)
                    out.write("| %s vs %s | %s | %.4f | %.4f | %+.4f | %.4f | %+.4f | %s |\n" % (
                        "+".join(cand), "+".join(ref), mname, np.mean(rv), np.mean(cv), gain, spread, worst, verdict))
    if groups:
        for target in (0.02, 0.05):
            out.write("\n**paired flips at iso-FP %d%%** (fixed - broken; pos/neg in brackets)\n\n"
                      "| pair | fixed | broken | net |\n|---|---|---|---|\n" % int(100 * target))
            for ref, cand in groups:
                for k, c in enumerate(cand):
                    r = ref[k] if len(ref) == len(cand) else ref[0]
                    f = M.paired_flips(S[r], S[c], y, target)
                    out.write("| %s -> %s | %d (%d/%d) | %d (%d/%d) | %+d |\n" % (
                        r, c, f["fixed"], f["fixed_pos"], f["fixed_neg"], f["broken"], f["broken_pos"],
                        f["broken_neg"], f["net"]))
    return w


def main(argv=None, out=sys.stdout):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--subsets", nargs="*", default=["all", "test"])
    ap.add_argument("--bootstrap", action="store_true")
    a = ap.parse_args(argv)
    labels = read_jsonl(a.labels)
    for r in labels:
        if "sec" not in r:
            r["sec"] = seconds_of_day(r.get("time"))
    scores = dict(load_scores(s) for s in a.scores)
    models = list(scores)
    groups = []
    for c in a.compare:
        ref, _, cand = c.partition(":")
        groups.append((ref.split(","), cand.split(",")))
    for sub in a.subsets:
        rows, y, S = prepare(labels, scores, models, None if sub == "all" else sub)
        if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
            out.write("\n### %s: not enough frames of both classes, skipped\n" % sub)
            continue
        w = report(rows, y, S, models, groups, sub, out)
        if a.bootstrap and groups:
            out.write("\n**bootstrap of the AUC difference (cand mean - ref mean), B=2000**\n\n"
                      "| comparison | resampling | weights | median | 95% interval | P(diff>0) | P(diff > cand spread) | valid/skipped |\n"
                      "|---|---|---|---|---|---|---|---|\n")
            for ref, cand in groups:
                for by_block in (False, True):
                    for weighted in (False, True):
                        md, lo, hi, p0, ps, n, sk = M.bootstrap_diff(rows, y, w, S, ref, cand, by_block=by_block,
                                                                     weighted=weighted)
                        out.write("| %s vs %s | %s | %s | %+.4f | [%+.4f, %+.4f] | %.3f | %.3f | %d/%d |\n" % (
                            "+".join(cand), "+".join(ref), "(day, block)" if by_block else "frame, by class",
                            "cluster-balanced" if weighted else "raw", md, lo, hi, p0, ps, n, sk))


if __name__ == "__main__":
    main()
