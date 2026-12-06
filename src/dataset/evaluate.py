"""Shared evaluator for E0-E3. Every experiment writes, for the TEST split:

    results/<EXP>/preds/<image_stem>.txt   one line per box: cls cx cy w h conf (normalised 0-1,
                                           class ids as in data/pcb/data.yaml; no file = no boxes)
    results/<EXP>/speed.json               {"fps": 12.3, "note": "optional text for the table"}

then:
    uv run python -m dataset.evaluate E1        -> results/E1/metrics.json + figures (same set as the
                                                   reference repo: confusion matrix (+normalised),
                                                   P/R/F1-vs-confidence and PR curves)
    uv run python -m dataset.evaluate --table   -> results/comparison.{csv,png}

A prediction is a TP if it has the same class as an unmatched GT box and IoU >= t
(greedy, highest confidence first), for t in 0.50, 0.55 .. 0.95. mAP50 / mAP75 / mAP50-95 and
P / R / F1 come from ultralytics' ap_per_class; P/R/F1 are at IoU 0.5 and the confidence
threshold that maximises mean F1. The confusion matrix uses conf > 0.25, IoU > 0.5
(ultralytics' val defaults). Methods without a score (classical) should write conf = 1.0.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .prepare import CLASSES, OUT, ROOT

RESULTS = ROOT / "results"
IOUV = np.linspace(0.5, 0.95, 10)  # IoU thresholds for mAP50-95; [0] = 0.5, [5] = 0.75
CM_CONF = 0.25
METRICS = ("precision", "recall", "f1", "map50", "map75", "map50_95")


def read_boxes(path: Path) -> np.ndarray:
    """-> (n, 6) array: cls cx cy w h conf (conf = 1 for GT files)."""
    if not path.exists():
        return np.zeros((0, 6))
    rows = [[float(v) for v in line.split()] for line in path.read_text().splitlines() if line.strip()]
    return np.array([r + [1.0] * (6 - len(r)) for r in rows]).reshape(-1, 6)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between (n,4) and (m,4) cx cy w h boxes."""
    a1, a2 = a[:, None, :2] - a[:, None, 2:] / 2, a[:, None, :2] + a[:, None, 2:] / 2
    b1, b2 = b[None, :, :2] - b[None, :, 2:] / 2, b[None, :, :2] + b[None, :, 2:] / 2
    inter = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None).prod(-1)
    return inter / (a[:, None, 2:].prod(-1) + b[None, :, 2:].prod(-1) - inter + 1e-12)


def match(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """-> (n_pred, len(IOUV)) bool TP flags (same class, IoU >= t, each GT used once per t)."""
    tp = np.zeros((len(pred), len(IOUV)), bool)
    if not len(pred) or not len(gt):
        return tp
    ious = iou(pred[:, 1:5], gt[:, 1:5])
    same = pred[:, None, 0] == gt[None, :, 0]
    order = np.argsort(-pred[:, 5], kind="stable")
    for k, t in enumerate(IOUV):
        used = np.zeros(len(gt), bool)
        for i in order:
            cand = np.where(same[i] & ~used, ious[i], 0)
            j = cand.argmax()
            if cand[j] >= t:
                tp[i, k] = used[j] = True
    return tp


def xyxy(b: np.ndarray):
    import torch

    return torch.tensor(np.concatenate([b[:, 1:3] - b[:, 3:5] / 2, b[:, 1:3] + b[:, 3:5] / 2], 1))


def evaluate_dirs(pred_dir: Path, gt_dir: Path, plot_dir: Path | None = None) -> dict:
    import torch
    from ultralytics.utils.metrics import ConfusionMatrix, ap_per_class

    names = dict(enumerate(CLASSES))
    cm = ConfusionMatrix(names=names)
    tps, confs, pcls, tcls = [], [], [], []
    for gt_file in sorted(gt_dir.glob("*.txt")):
        gt, pred = read_boxes(gt_file), read_boxes(pred_dir / gt_file.name)
        tps.append(match(pred, gt))
        cm.process_batch({"cls": torch.tensor(pred[:, 0]), "conf": torch.tensor(pred[:, 5]), "bboxes": xyxy(pred)},
                         {"cls": torch.tensor(gt[:, 0]), "bboxes": xyxy(gt)}, conf=CM_CONF, iou_thres=0.5)
        confs.append(pred[:, 5])
        pcls.append(pred[:, 0])
        tcls.append(gt[:, 0])
    tp, conf, pc, tc = (np.concatenate(x) for x in (tps, confs, pcls, tcls))
    plot = plot_dir is not None
    _, _, p, r, f1, ap, ucls, *_ = ap_per_class(tp, conf, pc, tc, plot=plot, save_dir=plot_dir or Path(), names=names)
    if plot:
        for normalize in (False, True):
            cm.plot(normalize=normalize, save_dir=plot_dir)
    support = {int(c): int((tc == c).sum()) for c in ucls}
    per_class = {CLASSES[c]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
                              "map50": float(ap[i, 0]), "map75": float(ap[i, 5]), "map50_95": float(ap[i].mean()),
                              "gt_boxes": support[c]} for i, c in enumerate(ucls)}
    overall = {k: float(np.mean([v[k] for v in per_class.values()])) for k in METRICS}
    return {"overall": {**overall, "gt_boxes": int(len(tc)), "pred_boxes": int(len(pc))}, "per_class": per_class,
            "confusion_matrix": {"order": CLASSES + ["background"], "rows_pred_cols_true": cm.matrix.astype(int).tolist(),
                                 "conf": CM_CONF}}


def evaluate(exp: str) -> dict:
    d = RESULTS / exp
    m = evaluate_dirs(d / "preds", OUT / "test" / "labels", plot_dir=d)
    speed = d / "speed.json"
    m["speed"] = json.loads(speed.read_text()) if speed.exists() else {}
    (d / "metrics.json").write_text(json.dumps(m, indent=1) + "\n")
    o = m["overall"]
    print(f"{exp}: P={o['precision']:.3f} R={o['recall']:.3f} F1={o['f1']:.3f} "
          f"mAP50={o['map50']:.3f} mAP75={o['map75']:.3f} mAP50-95={o['map50_95']:.3f} FPS={m['speed'].get('fps', '-')}")
    return m


def table():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {p.parent.name: json.loads(p.read_text()) for p in sorted(RESULTS.glob("*/metrics.json"))}
    if not runs:
        raise SystemExit("no results/*/metrics.json yet")
    cols = ["experiment", *METRICS, "fps"] + [f"map50_{c}" for c in CLASSES] + ["note"]
    with open(RESULTS / "comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for exp, m in runs.items():
            o = m["overall"]
            w.writerow([exp] + [round(o[k], 4) for k in METRICS]
                       + [m["speed"].get("fps", "")]
                       + [round(m["per_class"][c]["map50"], 4) for c in CLASSES]
                       + [m["speed"].get("note", "")])

    fig, ax = plt.subplots(figsize=(10, 4))
    x, wd = np.arange(len(CLASSES) + 1), 0.8 / len(runs)
    for i, (exp, m) in enumerate(runs.items()):
        v = [m["per_class"][c]["map50"] for c in CLASSES] + [m["overall"]["map50"]]
        ax.bar(x + i * wd - 0.4 + wd / 2, v, wd, label=exp)
    ax.set_xticks(x, CLASSES + ["OVERALL"], rotation=15)
    ax.set_ylabel("mAP@0.5 (test split)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=150)
    print((RESULTS / "comparison.csv").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", nargs="?", help="experiment folder under results/, e.g. E0")
    ap.add_argument("--table", action="store_true", help="combine all metrics.json into results/comparison.*")
    a = ap.parse_args()
    if a.exp:
        evaluate(a.exp)
    if a.table:
        table()


if __name__ == "__main__":
    main()
