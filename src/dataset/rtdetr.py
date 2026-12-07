"""E2 RT-DETR: transformer detector trained on our board-disjoint split with dataset.preprocess.AUGMENT.

    uv run python -m dataset.rtdetr --train          # train + evaluate -> results/E2_rtdetr/
    uv run python -m dataset.rtdetr --train --exp E2_rtdetr_1024 --imgsz 1024
    uv run python -m dataset.rtdetr --weights X.pt --exp NAME --note "..."   # inference + evaluate only
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from .evaluate import RESULTS, evaluate
from .prepare import CLASSES, OUT, ROOT, SEED
from .preprocess import AUGMENT

DEFAULT_MODEL = "rtdetr-l.pt"

RTDETR_RECIPE = dict(
    epochs=50, patience=0, imgsz=640, batch=-1, amp=False,
    optimizer="AdamW", lr0=1e-4, warmup_epochs=3.0,
)

# Milder RT-DETR overrides on top of dataset.preprocess.AUGMENT (disable mosaic for tiny-defect Hungarian matching)
RTDETR_AUG_OVERRIDES = dict(
    mosaic=0.0, degrees=5.0, scale=0.2,
)


def default_device() -> str:
    import torch

    return "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def default_batch(device: str) -> int:
    """CUDA: autobatch (-1); MPS/CPU: fixed mini-batch."""
    if device in ("mps", "cpu"):
        return 4
    return -1


def train(device: str, exp: str, model_name: str, overrides: dict) -> str:
    from ultralytics import RTDETR

    cfg = {**AUGMENT, **RTDETR_AUG_OVERRIDES, **RTDETR_RECIPE, **overrides}
    if "batch" not in overrides:
        cfg["batch"] = default_batch(device)
    r = RTDETR(model_name).train(
        data=str(OUT / "data.yaml"), device=device, seed=SEED, deterministic=True,
        project=str(ROOT / "runs"), name=exp, exist_ok=True, **cfg)
    best = ROOT / "weights" / f"{exp}_best.pt"
    best.parent.mkdir(exist_ok=True)
    shutil.copy2(r.save_dir / "weights" / "best.pt", best)
    log = r.save_dir / "results.csv"
    if log.exists():
        dest = RESULTS / exp
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(log, dest / "train_log.csv")
    return str(best)


def format_pred_lines(boxes_xywhn, cls_ids, confs, cls_map: dict[int, int]) -> str:
    """YOLO preds: cls cx cy w h conf (normalised), one line per box."""
    lines = []
    for (x, y, w, h), c, s in zip(boxes_xywhn, cls_ids, confs):
        ci = int(c)
        if ci not in cls_map:
            continue
        lines.append(f"{cls_map[ci]} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {s:.4f}\n")
    return "".join(lines)


def run(weights: str, exp: str, imgsz: int, note: str, device: str | None = None) -> dict:
    """Predict the test split, write results/<exp>/{preds,speed.json}, evaluate."""
    from ultralytics import RTDETR

    model = RTDETR(weights)
    if device is not None:
        model.to(device)
    cls_map = {i: CLASSES.index(n) for i, n in model.names.items() if n in CLASSES}
    assert len(set(cls_map.values())) == len(CLASSES), f"model classes don't cover ours: {model.names}"

    images = sorted((OUT / "test" / "images").glob("*.jpg"))
    out = RESULTS / exp / "preds"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    predict_kw = dict(imgsz=imgsz, verbose=False)
    if device is not None:
        predict_kw["device"] = device
    model.predict(str(images[0]), **predict_kw)  # warm-up
    t = 0.0
    for img in images:
        t0 = time.perf_counter()
        r = model.predict(str(img), conf=0.001, **predict_kw)[0]
        t += time.perf_counter() - t0
        lines = format_pred_lines(
            r.boxes.xywhn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist(), cls_map)
        (out / f"{img.stem}.txt").write_text(lines)

    (RESULTS / exp / "speed.json").write_text(json.dumps({
        "fps": round(len(images) / t, 2), "imgsz": imgsz, "device": str(model.device),
        "weights": str(Path(weights).resolve().relative_to(ROOT)), "note": note}, indent=1) + "\n")
    return evaluate(exp)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="train RT-DETR on our train split first")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"pretrained checkpoint (default {DEFAULT_MODEL})")
    ap.add_argument("--epochs", type=int, help="override recipe default 50")
    ap.add_argument("--patience", type=int, help="override recipe default 15 (0 = no early stopping)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, help="override batch (-1 autobatch on CUDA, else 4)")
    ap.add_argument("--lr0", type=float, help="optional initial learning rate")
    ap.add_argument("--device", default=None, help="0 / mps / cpu (default: best available)")
    ap.add_argument("--weights", help="inference only: weights to evaluate (default weights/<exp>_best.pt)")
    ap.add_argument("--exp", default="E2_rtdetr")
    ap.add_argument("--note", default="RT-DETR-L with dataset.preprocess.AUGMENT, board-disjoint split, seed 42")
    return ap


def main():
    a = build_parser().parse_args()
    device = a.device or default_device()
    overrides = {k: v for k, v in (
        ("epochs", a.epochs), ("patience", a.patience), ("imgsz", a.imgsz),
        ("batch", a.batch), ("lr0", a.lr0),
    ) if v is not None}
    if a.train:
        weights = train(device, a.exp, a.model, overrides)
    else:
        weights = a.weights or str(ROOT / "weights" / f"{a.exp}_best.pt")
    run(weights, a.exp, a.imgsz, a.note, device)


if __name__ == "__main__":
    main()