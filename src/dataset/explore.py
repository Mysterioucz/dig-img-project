"""Criterion 1 figures + stats from data/pcb (run dataset.prepare first).

    uv run python -m dataset.explore            -> results/dataset/{stats.json,*.png}
    uv run python -m dataset.explore --pred E0  -> results/E0/predictions.png (output visualisation)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .prepare import CLASSES, OUT, ROOT, SPLIT_FILE, SPLITS

RES = ROOT / "results" / "dataset"
COLORS = plt.cm.tab10.colors


def load_split(split: str):
    """Yield (image_path, [(cls, cx, cy, w, h), ...]) for one split."""
    for lbl in sorted((OUT / split / "labels").glob("*.txt")):
        rows = [tuple(float(v) for v in line.split()) for line in lbl.read_text().splitlines() if line]
        yield OUT / split / "images" / f"{lbl.stem}.jpg", [(int(r[0]), *r[1:]) for r in rows]


def to_px(row, W, H):
    _, cx, cy, bw, bh = row[:5]
    return int((cx - bw / 2) * W), int((cy - bh / 2) * H), int((cx + bw / 2) * W), int((cy + bh / 2) * H)


def crop(img, cx, cy, r=200):
    H, W = img.shape[:2]
    x, y = min(max(int(cx * W), r), W - r), min(max(int(cy * H), r), H - r)
    return img[y - r:y + r, x - r:x + r]


def template_pairs():
    """Template vs defective board vs |difference|: the idea behind the classical method (E1)."""
    fig, axes = plt.subplots(3, len(CLASSES), figsize=(3.2 * len(CLASSES), 10))
    for c in range(len(CLASSES)):
        path, rows = next((p, r) for p, r in load_split("train") if any(x[0] == c for x in r))
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        tpl = cv2.cvtColor(cv2.imread(str(OUT / "templates" / f"{path.stem.split('_')[0]}.JPG")), cv2.COLOR_BGR2RGB)
        diff = np.abs(img.astype(int) - tpl.astype(int)).max(2)
        _, cx, cy, _, _ = next(r for r in rows if r[0] == c)
        for row, (im, title) in enumerate([(tpl, "template (defect-free)"), (img, f"{CLASSES[c]}"),
                                           (diff, "|defect - template|")]):
            axes[row, c].imshow(crop(im, cx, cy), cmap="inferno" if row == 2 else None, vmax=80 if row == 2 else None)
            axes[row, c].set_title(title, fontsize=9)
    for a in axes.flat:
        a.axis("off")
    fig.suptitle("Each defective image has a pixel-aligned defect-free template (400x400 px crops)")
    fig.tight_layout()
    fig.savefig(RES / "template_pairs.png", dpi=110)


def predictions(exp: str, conf: float = 0.25):
    """Test-set crops with GT vs predictions: TP green, FP red, FN (missed) yellow."""
    from .evaluate import RESULTS, iou, match, read_boxes

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for c in range(len(CLASSES)):
        # first test image of this class, zoom on its first GT box
        path, gt_rows = next((p, r) for p, r in load_split("test") if any(x[0] == c for x in r))
        gt = np.array(gt_rows, float).reshape(-1, 5)
        pred = read_boxes(RESULTS / exp / "preds" / f"{path.stem}.txt")
        pred = pred[pred[:, 5] >= conf]
        tp = match(pred, np.c_[gt, np.ones(len(gt))])[:, 0]
        # a GT box is found if some TP prediction of its class overlaps it with IoU >= 0.5
        hit = ((iou(gt[:, 1:5], pred[tp, 1:5]) >= 0.5) & (gt[:, None, 0] == pred[None, tp, 0])).any(1) \
            if tp.any() else np.zeros(len(gt), bool)
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        th = max(3, W // 600)
        for g in gt[~hit]:
            x1, y1, x2, y2 = to_px(g, W, H)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 220, 0), th)
        for b, ok in zip(pred, tp):
            x1, y1, x2, y2 = to_px(b, W, H)
            col = (0, 200, 0) if ok else (255, 0, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, th)
            cv2.putText(img, f"{CLASSES[int(b[0])][:9]} {b[5]:.2f}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
        ax = axes.flat[c]
        first = gt[gt[:, 0] == c][0]
        ax.imshow(crop(img, first[1], first[2], 300))
        ax.set_title(f"{path.name}  (GT {len(gt)}, TP {int(tp.sum())}, FP {int((~tp).sum())}, FN {int((~hit).sum())})",
                     fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{exp} on test boards, conf >= {conf}:  green = TP,  red = FP (wrong/extra),  yellow = missed GT")
    fig.tight_layout()
    fig.savefig(RESULTS / exp / "predictions.png", dpi=110)
    print(f"-> results/{exp}/predictions.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", metavar="EXP", help="draw predictions of results/<EXP>/preds instead")
    a = ap.parse_args()
    if a.pred:
        return predictions(a.pred)

    RES.mkdir(parents=True, exist_ok=True)
    split_info = json.loads(SPLIT_FILE.read_text())
    stats = {"classes": CLASSES, "boards": split_info["boards"], "splits": {}}
    sizes = {c: [] for c in CLASSES}  # box sqrt(area) in pixels
    samples = {}

    for s in SPLITS:
        imgs, boxes, shapes = 0, Counter(), Counter()
        for path, rows in load_split(s):
            imgs += 1
            W, H = Image.open(path).size  # header only, no decode
            shapes[f"{W}x{H}"] += 1
            for c, cx, cy, bw, bh in rows:
                boxes[CLASSES[c]] += 1
                sizes[CLASSES[c]].append(float(np.sqrt(bw * W * bh * H)))
                samples.setdefault(c, (path, rows))
        stats["splits"][s] = {"images": imgs, "boxes": dict(boxes), "total_boxes": sum(boxes.values()),
                              "image_sizes": dict(shapes)}
    stats["box_side_px_percentiles"] = {
        c: dict(zip(("p5", "p50", "p95"), np.percentile(v, [5, 50, 95]).round(1).tolist())) for c, v in sizes.items()}
    (RES / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")

    # class distribution per split
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(CLASSES))
    for i, s in enumerate(SPLITS):
        v = [stats["splits"][s]["boxes"].get(c, 0) for c in CLASSES]
        bars = ax.bar(x + (i - 1) * 0.27, v, 0.27, label=f"{s} ({stats['splits'][s]['images']} img)", color=COLORS[i])
        ax.bar_label(bars, fontsize=7)
    ax.set_xticks(x, CLASSES, rotation=15)
    ax.set_ylabel("defect boxes")
    ax.set_title("Class distribution per split (board-disjoint)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
    ax.legend(ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(RES / "class_distribution.png", dpi=150)

    # box size histogram
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(list(sizes.values()), bins=30, stacked=True, label=CLASSES, color=COLORS[:len(CLASSES)])
    ax.set_xlabel("box side, sqrt(w*h) in pixels (images are ~3000 px wide)")
    ax.set_ylabel("boxes")
    ax.set_title("Defect sizes: tiny objects")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "box_sizes.png", dpi=150)

    # one labelled sample per class: full board + zoomed crop
    fig, axes = plt.subplots(2, len(CLASSES), figsize=(4 * len(CLASSES), 7))
    for c, (path, rows) in sorted(samples.items()):
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        for row in rows:
            x1, y1, x2, y2 = to_px(row, W, H)
            cv2.rectangle(img, (x1, y1), (x2, y2), [int(255 * v) for v in COLORS[row[0]]], max(2, W // 400))
        _, cx, cy, _, _ = next(r for r in rows if r[0] == c)
        axes[0, c].imshow(img)
        axes[0, c].set_title(f"{CLASSES[c]}\n{path.name}", fontsize=9)
        axes[1, c].imshow(crop(img, cx, cy, 150))
        axes[1, c].set_title("zoom 300x300 px", fontsize=8)
    for a in axes.flat:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(RES / "samples.png", dpi=120)
    template_pairs()

    print(json.dumps(stats["splits"], indent=1))


if __name__ == "__main__":
    main()
