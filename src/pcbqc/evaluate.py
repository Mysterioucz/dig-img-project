"""One evaluator for every track and method.

    python -m pcbqc.evaluate --gt data/gt/copper_trace.jsonl \
        --pred results/copper_trace/classical/predictions.jsonl --split data/splits/copper_trace.json

Writes next to the predictions file:
    metrics.json   numbers for the comparison table
    failures.csv   every FP / FN / wrong-attribute / wrong-verdict case,
                   with empty `cause` and `note` columns for the owner to fill in
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .schema import LABELS, ImageResult, iou, read_jsonl

ATTR_KEYS = ("bands", "value_ohm")  # attributes compared for track C


def match(preds, gts, thr):
    """Greedy match by score within one image and one class.
    Returns (pred_flags, gt_matched, pairs) where pred_flags[i] = (score, is_tp, best_iou)."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i].score)
    used = [False] * len(gts)
    flags, pairs = [None] * len(preds), []
    for i in order:
        best, bj = 0.0, -1
        for j, g in enumerate(gts):
            o = iou(preds[i].bbox, g.bbox)
            if o > best and not used[j]:
                best, bj = o, j
        if bj >= 0 and best >= thr:
            used[bj] = True
            flags[i] = (preds[i].score, True, best)
            pairs.append((preds[i], gts[bj]))
        else:
            # report the best IoU against any GT, so "almost right" boxes are visible
            any_best = max((iou(preds[i].bbox, g.bbox) for g in gts), default=0.0)
            flags[i] = (preds[i].score, False, any_best)
    return flags, used, pairs


def average_precision(scores, tps, n_gt):
    """All-point interpolated AP (VOC 2010+/COCO style at a single IoU)."""
    if n_gt == 0:
        return None
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores, float), kind="stable")
    tp = np.asarray(tps, float)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _attr_equal(key, a, b):
    if a is None or b is None:
        return False
    if key == "value_ohm":
        return math.isclose(float(a), float(b), rel_tol=1e-6)
    return a == b


def evaluate(gt: dict[str, ImageResult], pred: dict[str, ImageResult],
             iou_thr=0.5, score_thr=0.0):
    track = next(iter(gt.values())).track
    labels = LABELS[track]
    failures = []
    ap_scores, ap_tps = defaultdict(list), defaultdict(list)
    n_gt = defaultdict(int)
    tp_c, fp_c, fn_c = defaultdict(int), defaultdict(int), defaultdict(int)
    attr_hit, attr_n = defaultdict(int), defaultdict(int)
    vc = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}  # positive = FAIL (defective board)
    runtimes, missing = [], []

    for iid, g in gt.items():
        p = pred.get(iid)
        if p is None:
            missing.append(iid)
            p = ImageResult(iid, track, "missing", g.image_size, "PASS", [])
        if p.runtime_ms is not None:
            runtimes.append(p.runtime_ms)

        # image-level verdict
        key = ("T" if p.verdict == g.verdict else "F") + ("P" if p.verdict == "FAIL" else "N")
        vc[key] += 1
        if p.verdict != g.verdict:
            failures.append({"image_id": iid, "type": f"VERDICT_{key}", "label": "",
                             "bbox": "", "score": "", "iou": "",
                             "detail": f"pred={p.verdict} gt={g.verdict}"})

        for lab in labels:
            gts = [d for d in g.detections if d.label == lab]
            pall = [d for d in p.detections if d.label == lab]
            n_gt[lab] += len(gts)
            # AP uses every prediction
            flags, _, _ = match(pall, gts, iou_thr)
            for s, t, _ in flags:
                ap_scores[lab].append(s)
                ap_tps[lab].append(t)
            # P/R/F1 and failures use predictions above score_thr
            pth = [d for d in pall if d.score >= score_thr]
            flags, used, pairs = match(pth, gts, iou_thr)
            for d, (s, t, o) in zip(pth, flags):
                if t:
                    tp_c[lab] += 1
                else:
                    fp_c[lab] += 1
                    failures.append({"image_id": iid, "type": "FP", "label": lab,
                                     "bbox": json.dumps([round(v, 1) for v in d.bbox]),
                                     "score": round(s, 3), "iou": round(o, 3), "detail": ""})
            for gd, u in zip(gts, used):
                if not u:
                    fn_c[lab] += 1
                    failures.append({"image_id": iid, "type": "FN", "label": lab,
                                     "bbox": json.dumps([round(v, 1) for v in gd.bbox]),
                                     "score": "", "iou": "", "detail": ""})
            for pd, gd in pairs:
                for k in ATTR_KEYS:
                    if k in gd.attrs:
                        attr_n[k] += 1
                        ok = _attr_equal(k, pd.attrs.get(k), gd.attrs[k])
                        attr_hit[k] += ok
                        if not ok:
                            failures.append({
                                "image_id": iid, "type": "ATTR_MISMATCH", "label": lab,
                                "bbox": json.dumps([round(v, 1) for v in pd.bbox]),
                                "score": round(pd.score, 3), "iou": "",
                                "detail": f"{k}: pred={pd.attrs.get(k)} gt={gd.attrs[k]}"})

    per_class = {}
    for lab in labels:
        p_, r_, f_ = _prf(tp_c[lab], fp_c[lab], fn_c[lab])
        per_class[lab] = {"n_gt": n_gt[lab], "tp": tp_c[lab], "fp": fp_c[lab], "fn": fn_c[lab],
                          "precision": p_, "recall": r_, "f1": f_,
                          "ap50": average_precision(ap_scores[lab], ap_tps[lab], n_gt[lab])}
    aps = [c["ap50"] for c in per_class.values() if c["ap50"] is not None]
    TP, FP, FN = sum(tp_c.values()), sum(fp_c.values()), sum(fn_c.values())
    mp, mr, mf = _prf(TP, FP, FN)
    pos, neg = vc["TP"] + vc["FN"], vc["TN"] + vc["FP"]
    n_img = len(gt)

    metrics = {
        "track": track,
        "method": next(iter(pred.values())).method if pred else "none",
        "iou_thr": iou_thr, "score_thr": score_thr,
        "n_images": n_img, "n_missing_predictions": len(missing),
        "detection": {
            "map50": float(np.mean(aps)) if aps else None,
            "micro_precision": mp, "micro_recall": mr, "micro_f1": mf,
            "macro_f1": float(np.mean([c["f1"] for c in per_class.values() if c["n_gt"] > 0]))
            if any(c["n_gt"] for c in per_class.values()) else None,
            "per_class": per_class,
        },
        "verdict": {
            **vc,
            "accuracy": (vc["TP"] + vc["TN"]) / n_img if n_img else None,
            "defect_recall": vc["TP"] / pos if pos else None,        # boards caught
            "escape_rate": vc["FN"] / pos if pos else None,          # bad boards shipped
            "false_alarm_rate": vc["FP"] / neg if neg else None,     # good boards rejected
        },
        "attributes": {k: {"n": attr_n[k], "accuracy": attr_hit[k] / attr_n[k]}
                       for k in attr_n},
        "runtime_ms": {"mean": float(np.mean(runtimes)), "p95": float(np.percentile(runtimes, 95))}
        if runtimes else None,
    }
    return metrics, failures, missing


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--split", help="split JSON; only images in --subset are scored")
    ap.add_argument("--subset", default="test")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--score-thr", type=float, default=0.25,
                    help="threshold for P/R/F1 and failures.csv (AP always uses all)")
    ap.add_argument("--out", help="output dir (default: folder of --pred)")
    args = ap.parse_args(argv)

    gt = {r.image_id: r for r in read_jsonl(args.gt)}
    pred = {r.image_id: r for r in read_jsonl(args.pred)}
    if args.split:
        keep = set(json.loads(Path(args.split).read_text())[args.subset])
        gt = {k: v for k, v in gt.items() if k in keep}
    pred = {k: v for k, v in pred.items() if k in gt}
    if not gt:
        raise SystemExit("no ground-truth images to score")

    metrics, failures, missing = evaluate(gt, pred, args.iou, args.score_thr)
    out = Path(args.out or Path(args.pred).parent)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (out / "failures.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["image_id", "type", "label", "bbox", "score", "iou", "detail", "cause", "note"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in failures:
            w.writerow({**row, "cause": "", "note": ""})

    d, v = metrics["detection"], metrics["verdict"]
    fmt = lambda x: "-" if x is None else f"{x:.3f}"
    print(f"[{metrics['track']}/{metrics['method']}] images={metrics['n_images']} "
          f"missing={len(missing)}")
    print(f"  mAP50={fmt(d['map50'])}  P={fmt(d['micro_precision'])}  "
          f"R={fmt(d['micro_recall'])}  F1={fmt(d['micro_f1'])}")
    print(f"  verdict: acc={fmt(v['accuracy'])}  defect_recall={fmt(v['defect_recall'])}  "
          f"false_alarm={fmt(v['false_alarm_rate'])}")
    for k, a in metrics["attributes"].items():
        print(f"  attr {k}: acc={fmt(a['accuracy'])} (n={a['n']})")
    print(f"  -> {out/'metrics.json'}, {out/'failures.csv'} ({len(failures)} rows)")


if __name__ == "__main__":
    main()
