"""E0 baseline: the reference repo's training recipe, re-run on OUR board-disjoint split.

    uv run python -m dataset.baseline --train          # train (GPU/Colab recommended) + evaluate -> results/E0/
    uv run python -m dataset.baseline --train --patience 0 --exp E0_full50 --note "..."   # all 50 epochs
    uv run python -m dataset.baseline --weights X.pt --exp NAME --note "..."   # inference + evaluate only

Why we retrain instead of using the repo's released weights: the repo split PCB_DATASET at
image level (random.Random(42) over a filesystem-ordered file list). The file order can't be
reproduced, and an image-level split puts every board in its train set anyway, so the
released model has seen our test boards. We keep its recipe (stage 1 of
pcb-defect-detection/modelling_copper_track.ipynb) and train only on data/pcb/train with seed 42.
The released weights are still evaluated as E0_repo_* (leaked upper bound) for reference.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from .evaluate import RESULTS, evaluate
from .prepare import CLASSES, OUT, ROOT, SEED

# repo class name -> ours; the repo's other 4 classes don't exist in PCB_DATASET
REPO_TO_OURS = {"Missing hole": "missing_hole", "Mouse bite": "mouse_bite", "Open": "open_circuit",
                "Short": "short", "Spur": "spur", "Spurious copper": "spurious_copper"}

# stage-1 hyper-parameters copied from the reference notebook ("model_general")
REPO_RECIPE = dict(
    imgsz=640, epochs=50, patience=5, freeze=10, batch=-1, amp=True,
    hsv_h=0.5, hsv_s=0.7, hsv_v=0.6, degrees=180, translate=0.3, scale=0.5, shear=30,
    perspective=0.001, flipud=0.5, fliplr=0.5,
    mosaic=0.0, erasing=0.0, bgr=0.0, mixup=0.0, cutmix=0.0,
)  # dropped: auto_augment=0.0 (classify-only, rejected by new ultralytics), cache="disk" (speed only, writes 9 GB)


def default_device() -> str:
    import torch

    return "0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def train(device: str, exp: str, overrides: dict) -> str:
    from ultralytics import YOLO

    cfg = {**REPO_RECIPE, **overrides}
    if device in ("mps", "cpu"):
        cfg["batch"] = 8  # autobatch (-1) only works on CUDA
    r = YOLO("yolo11n.pt").train(
        data=str(OUT / "data.yaml"), device=device, seed=SEED, deterministic=True,
        project=str(ROOT / "runs"), name=exp, exist_ok=True, **cfg)
    best = ROOT / "weights" / f"{exp}_best.pt"
    best.parent.mkdir(exist_ok=True)
    shutil.copy2(r.save_dir / "weights" / "best.pt", best)
    return str(best)


def run(weights: str, exp: str, imgsz: int, note: str) -> dict:
    """Predict the test split, write results/<exp>/{preds,speed.json}, evaluate."""
    from ultralytics import YOLO

    model = YOLO(weights)
    names = {i: REPO_TO_OURS.get(n, n) for i, n in model.names.items()}
    cls_map = {i: CLASSES.index(n) for i, n in names.items() if n in CLASSES}
    assert len(set(cls_map.values())) == len(CLASSES), f"model classes don't cover ours: {model.names}"

    images = sorted((OUT / "test" / "images").glob("*.jpg"))
    out = RESULTS / exp / "preds"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    model.predict(str(images[0]), imgsz=imgsz, verbose=False)  # warm-up
    t = 0.0
    for img in images:
        t0 = time.perf_counter()
        r = model.predict(str(img), imgsz=imgsz, conf=0.001, verbose=False)[0]
        t += time.perf_counter() - t0
        lines = [f"{cls_map[int(c)]} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {s:.4f}\n"
                 for (x, y, w, h), c, s in zip(r.boxes.xywhn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())
                 if int(c) in cls_map]
        (out / f"{img.stem}.txt").write_text("".join(lines))

    (RESULTS / exp / "speed.json").write_text(json.dumps({
        "fps": round(len(images) / t, 2), "imgsz": imgsz, "device": str(model.device),
        "weights": str(Path(weights).resolve().relative_to(ROOT)), "note": note}, indent=1) + "\n")
    return evaluate(exp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="train the repo recipe on our train split first")
    ap.add_argument("--epochs", type=int, help="override the recipe's 50 (e.g. 1 for a smoke test)")
    ap.add_argument("--patience", type=int, help="override the recipe's 5 (0 = no early stopping)")
    ap.add_argument("--device", default=None, help="0 / mps / cpu (default: best available)")
    ap.add_argument("--weights", help="inference only: weights to evaluate (default weights/<exp>_best.pt)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--exp", default="E0")
    ap.add_argument("--note", default="repo recipe (YOLO11n, stage 1) retrained on our board-disjoint train split, seed 42")
    a = ap.parse_args()

    overrides = {k: v for k, v in (("epochs", a.epochs), ("patience", a.patience)) if v is not None}
    if a.train:
        weights = train(a.device or default_device(), a.exp, overrides)
    else:
        weights = a.weights or str(ROOT / "weights" / f"{a.exp}_best.pt")
    run(weights, a.exp, a.imgsz, a.note)


if __name__ == "__main__":
    main()
