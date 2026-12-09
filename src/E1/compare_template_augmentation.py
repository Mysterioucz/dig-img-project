"""Compare E1 predictions using validation-selected confidence thresholds.

    uv run python -m E1.compare_template_augmentation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dataset.evaluate import RESULTS, match, read_boxes
from dataset.prepare import CLASSES, OUT


def collect(pred_dir: Path, gt_dir: Path):
    gt_files = sorted(gt_dir.glob("*.txt"))
    if not gt_files or not pred_dir.is_dir():
        raise ValueError(f"Missing ground truth or predictions: {gt_dir}, {pred_dir}")
    if {p.name for p in pred_dir.glob("*.txt")} != {p.name for p in gt_files}:
        raise ValueError(f"Prediction filenames do not match ground truth in {pred_dir}")
    scores, correct, predicted = [], [], []
    targets = np.zeros(len(CLASSES), dtype=int)
    for gt_file in gt_files:
        gt, pred = read_boxes(gt_file), read_boxes(pred_dir / gt_file.name)
        targets += np.bincount(gt[:, 0].astype(int), minlength=len(CLASSES))
        scores.append(pred[:, 5])
        predicted.append(pred[:, 0].astype(int))
        correct.append(match(pred, gt)[:, 0])
    if (targets == 0).any():
        raise ValueError("Every class must have ground-truth boxes to compute macro scores")
    return np.concatenate(scores), np.concatenate(predicted), np.concatenate(correct), targets


def scores_at(data, thresholds):
    scores, predicted, correct, targets = data
    thresholds = np.atleast_1d(thresholds)
    p = np.zeros((len(CLASSES), len(thresholds)))
    r = np.zeros_like(p)
    f = np.zeros_like(p)
    for cls in range(len(CLASSES)):
        indices = np.flatnonzero(predicted == cls)
        order = indices[np.argsort(-scores[indices], kind="stable")]
        count = np.searchsorted(-scores[order], -thresholds, side="right")
        cumulative = np.r_[0, np.cumsum(correct[order])]
        tp = cumulative[count]
        p[cls] = np.divide(tp, count, out=np.zeros_like(tp, dtype=float), where=count > 0)
        r[cls] = tp / targets[cls]
        f[cls] = np.divide(2 * p[cls] * r[cls], p[cls] + r[cls],
                           out=np.zeros(len(thresholds)), where=(p[cls] + r[cls]) > 0)
    return p.mean(axis=0), r.mean(axis=0), f.mean(axis=0)


def select_threshold(data):
    thresholds = np.unique(data[0])
    if not len(thresholds):
        raise ValueError("No predictions in validation set")
    f1 = scores_at(data, thresholds)[2]
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def result(folder: Path, threshold: float):
    data = collect(folder / "preds", OUT / "test" / "labels")
    precision, recall, f1 = scores_at(data, [threshold])
    metrics = json.loads((folder / "metrics.json").read_text())
    return {
        "confidence_threshold": threshold,
        "precision": float(precision[0]), "recall": float(recall[0]), "f1": float(f1[0]),
        "map50": metrics["overall"]["map50"], "map50_95": metrics["overall"]["map50_95"],
        "fps": metrics["speed"].get("fps"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-val", type=Path, help="baseline validation predictions; selects discrete max-F1 threshold")
    parser.add_argument("--baseline-cutoff", type=float, default=0.82802158,
                        help="preselected validation cutoff if baseline validation predictions are unavailable")
    args = parser.parse_args()
    baseline = RESULTS / "E1_template_svm"
    augmented = RESULTS / "E1_template_svm_augmented"
    base_threshold = (select_threshold(collect(args.baseline_val, OUT / "val" / "labels"))
                      if args.baseline_val else args.baseline_cutoff)
    aug_threshold = select_threshold(collect(augmented / "val_preds", OUT / "val" / "labels"))
    comparison = {
        "method": "macro average of per-class discrete P/R/F1; class-aware one-to-one matching at IoU >= 0.5",
        "baseline_threshold_source": "validation discrete max-F1" if args.baseline_val else "previously selected validation smoothed max-F1",
        "augmented_threshold_source": "validation discrete max-F1",
        "baseline": result(baseline, base_threshold),
        "augmented": result(augmented, aug_threshold),
    }
    path = augmented / "fixed_threshold_comparison.json"
    path.write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps(comparison, indent=2))
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
