"""E2 Faster R-CNN: two-stage CNN detector (torchvision, ResNet-50 + FPN v2, COCO-pretrained)
trained on our board-disjoint split.

    python -m dataset.frcnn --train                       # train + evaluate -> results/E2_frcnn/
    python -m dataset.frcnn --train --exp E2_frcnn_1024 --min-size 1024 --max-size 1600
    python -m dataset.frcnn --weights X.pt --exp NAME     # inference + evaluate only

Not an Ultralytics model, so it is trained with a plain PyTorch loop. The output follows the shared
contract (results/<EXP>/preds/*.txt + speed.json) and is scored by dataset.evaluate like every
other experiment. The val score used for model selection uses the same matching (evaluate.match)
and the same AP code (ultralytics ap_per_class).

Changes for tiny defects (median box side 49-78 px on ~3000 px images, ~20-30 px after resizing):
  - anchors 16-256 px instead of torchvision's 32-512 px (same count per location, so the
    COCO-pretrained RPN weights still load)
  - input resized so the short side is 800 px (torchvision default; try 1024)
Augmentation: flips + 90-degree rotations (boards have no orientation) and the HSV jitter
of dataset.preprocess.AUGMENT.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from .evaluate import RESULTS, evaluate, match, read_boxes
from .prepare import CLASSES, OUT, ROOT, SEED
from .preprocess import AUGMENT

RECIPE = dict(epochs=30, patience=8, batch=2, lr=0.005, min_size=800, max_size=1333)


# ------------------------------------------------------------------ data ----
def resize_shape(h: int, w: int, min_size: int, max_size: int) -> tuple[int, int]:
    """Same rule as torchvision's GeneralizedRCNNTransform: short side -> min_size, long side <= max_size."""
    s = min(min_size / min(h, w), max_size / max(h, w))
    return round(h * s), round(w * s)


def load_image(path: Path, min_size: int, max_size: int) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    nh, nw = resize_shape(h, w, min_size, max_size)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def yolo_to_xyxy(rows: np.ndarray, w: int, h: int) -> np.ndarray:
    """(n,>=5) cls cx cy w h (normalised) -> (n,4) pixel xyxy."""
    cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1).astype(np.float32)


def xyxy_to_rows(boxes: np.ndarray, scores: np.ndarray, cls: np.ndarray, w: int, h: int) -> np.ndarray:
    """pixel xyxy -> (n,6) cls cx cy w h conf (normalised), the shared prediction format."""
    if not len(boxes):
        return np.zeros((0, 6))
    x1, y1, x2, y2 = boxes.T
    return np.stack([cls, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h, scores], 1)


def augment(img: np.ndarray, boxes: np.ndarray, rng: random.Random):
    """Flips, 0-3 x 90-degree rotation, HSV jitter (AUGMENT's hsv_h/s/v). Boxes are pixel xyxy."""
    b = boxes.copy()
    h, w = img.shape[:2]
    if rng.random() < AUGMENT["fliplr"]:
        img, b[:, [0, 2]] = img[:, ::-1], w - b[:, [2, 0]]
    if rng.random() < AUGMENT["flipud"]:
        img, b[:, [1, 3]] = img[::-1], h - b[:, [3, 1]]
    for _ in range(rng.randint(0, 3)):  # np.rot90 = 90 degrees counter-clockwise: (x, y) -> (y, w - x)
        w = img.shape[1]
        img = np.rot90(img)
        b = np.stack([b[:, 1], w - b[:, 2], b[:, 3], w - b[:, 0]], 1)
    gains = np.array([rng.uniform(-1, 1) for _ in range(3)]) * [AUGMENT["hsv_h"], AUGMENT["hsv_s"], AUGMENT["hsv_v"]] + 1
    hsv = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] * gains[0]) % 180
    hsv[..., 1:] = np.clip(hsv[..., 1:] * gains[1:], 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB), b.astype(np.float32)


class PCBDataset:
    """data/pcb/<split>: images resized like the model expects, YOLO labels -> torchvision targets."""

    def __init__(self, split: str, min_size: int, max_size: int, train: bool = False, seed: int = SEED):
        self.images = sorted((OUT / split / "images").glob("*.jpg"))
        self.labels = OUT / split / "labels"
        self.min_size, self.max_size, self.train = min_size, max_size, train
        self.rng = random.Random(seed)
        if not self.images:
            raise SystemExit(f"no images in {OUT / split / 'images'}: run python -m dataset.prepare")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        import torch

        path = self.images[i]
        img = load_image(path, self.min_size, self.max_size)
        h, w = img.shape[:2]
        gt = read_boxes(self.labels / f"{path.stem}.txt")
        boxes, cls = yolo_to_xyxy(gt, w, h), gt[:, 0].astype(np.int64)
        if self.train:
            img, boxes = augment(img, boxes, self.rng)
        keep = ((boxes[:, 2] - boxes[:, 0]) >= 1) & ((boxes[:, 3] - boxes[:, 1]) >= 1)
        target = {"boxes": torch.from_numpy(boxes[keep]).reshape(-1, 4),
                  "labels": torch.from_numpy(cls[keep] + 1)}  # 0 = background in torchvision
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255, target, path.stem


def worker_init(worker_id: int):
    import torch

    info = torch.utils.data.get_worker_info()
    info.dataset.rng = random.Random(SEED * 1000 + worker_id + torch.initial_seed() % 1000)


def collate(batch):
    return tuple(zip(*batch))


# ----------------------------------------------------------------- model ----
def build_model(min_size: int, max_size: int, small_anchors: bool = True, pretrained: bool = True):
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, min_size=min_size, max_size=max_size)
    if small_anchors:
        model.rpn.anchor_generator = AnchorGenerator(sizes=((16,), (32,), (64,), (128,), (256,)),
                                                     aspect_ratios=((0.5, 1.0, 2.0),) * 5)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(CLASSES) + 1)
    # keep low-score boxes like the other experiments (conf=0.001, max 300 per image)
    model.roi_heads.score_thresh = 0.001
    model.roi_heads.detections_per_img = 300
    return model


def load_weights(path: str, device: str):
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["min_size"], ck["max_size"], ck["small_anchors"], pretrained=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def predict_rows(model, img_tensor, device: str) -> np.ndarray:
    """One image tensor (3,H,W) -> (n,6) cls cx cy w h conf, sorted by confidence."""
    import torch

    with torch.no_grad():
        o = model([img_tensor.to(device)])[0]
    boxes, scores, cls = (o[k].float().cpu().numpy() for k in ("boxes", "scores", "labels"))
    rows = xyxy_to_rows(boxes, scores, cls - 1, img_tensor.shape[2], img_tensor.shape[1])
    return rows[np.argsort(-rows[:, 5], kind="stable")]


def val_map(model, ds: PCBDataset, device: str) -> dict:
    """mAP on a split with evaluate.match + ultralytics ap_per_class (no files, no plots)."""
    from ultralytics.utils.metrics import ap_per_class

    model.eval()
    tps, confs, pcls, tcls = [], [], [], []
    for i in range(len(ds)):
        img, _, stem = ds[i]
        pred, gt = predict_rows(model, img, device), read_boxes(ds.labels / f"{stem}.txt")
        tps.append(match(pred, gt))
        confs.append(pred[:, 5]), pcls.append(pred[:, 0]), tcls.append(gt[:, 0])
    tp, conf, pc, tc = (np.concatenate(x) for x in (tps, confs, pcls, tcls))
    _, _, p, r, _, ap, *_ = ap_per_class(tp, conf, pc, tc)
    return {"P": float(p.mean()), "R": float(r.mean()), "mAP50": float(ap[:, 0].mean()), "mAP50-95": float(ap.mean())}


# ----------------------------------------------------------------- train ----
def train(exp: str, a, device: str) -> str:
    import torch

    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    tr = PCBDataset("train", a.min_size, a.max_size, train=True)
    va = PCBDataset("val", a.min_size, a.max_size)
    if a.fraction < 1:
        tr.images = tr.images[: max(2, int(len(tr) * a.fraction))]
        va.images = va.images[: max(2, int(len(va) * a.fraction))]
    loader = torch.utils.data.DataLoader(
        tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, collate_fn=collate, drop_last=True,
        pin_memory=True, persistent_workers=a.workers > 0, worker_init_fn=worker_init,
        generator=torch.Generator().manual_seed(SEED))

    model = build_model(a.min_size, a.max_size, small_anchors=not a.default_anchors).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)
    iters, total = len(loader), len(loader) * a.epochs
    warmup = min(300, iters)

    def lr_factor(step):  # linear warm-up, then cosine to 5 %
        if step < warmup:
            return 0.001 + 0.999 * step / warmup
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda")
    run_dir = ROOT / "runs" / exp
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = ROOT / "weights" / f"{exp}_best.pt"
    best_path.parent.mkdir(exist_ok=True)
    log = RESULTS / exp / "train_log.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    fields = ["epoch", "loss", "loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg",
              "val_P", "val_R", "val_mAP50", "val_mAP50-95", "lr", "minutes"]
    with open(log, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    def save(path, epoch, score):
        torch.save({"model": model.state_dict(), "min_size": a.min_size, "max_size": a.max_size,
                    "small_anchors": not a.default_anchors, "classes": CLASSES, "epoch": epoch,
                    "val_mAP50-95": score}, path)

    best, bad, t_start = -1.0, 0, time.time()
    print(f"train {len(tr)} images, val {len(va)}, {iters} iters/epoch, device {device}")
    for epoch in range(1, a.epochs + 1):
        model.train()
        sums, t0 = {}, time.time()
        for i, (imgs, targets, _) in enumerate(loader):
            imgs = [im.to(device, non_blocking=True) for im in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.amp.autocast("cuda"):
                losses = model(imgs, targets)
                loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                print(f"non-finite loss at epoch {epoch} iter {i}, batch skipped")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            for k, v in {**losses, "loss": loss}.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            if i % 50 == 0 or i == iters - 1:
                print(f"epoch {epoch}/{a.epochs} iter {i + 1}/{iters} loss {loss.item():.3f} "
                      f"lr {opt.param_groups[0]['lr']:.5f} gpu {torch.cuda.max_memory_allocated() / 2**30:.1f}G "
                      f"{time.time() - t0:.0f}s", flush=True)
        v = val_map(model, va, device)
        row = {"epoch": epoch, **{k: round(sums.get(k, 0) / iters, 4) for k in fields[1:6]},
               **{f"val_{k}": round(x, 4) for k, x in v.items()},
               "lr": round(opt.param_groups[0]["lr"], 6), "minutes": round((time.time() - t_start) / 60, 1)}
        with open(log, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
        print(f"== epoch {epoch}: val P {v['P']:.3f} R {v['R']:.3f} mAP50 {v['mAP50']:.3f} "
              f"mAP50-95 {v['mAP50-95']:.3f}", flush=True)
        save(run_dir / "last.pt", epoch, v["mAP50-95"])
        if v["mAP50-95"] > best:
            best, bad = v["mAP50-95"], 0
            save(best_path, epoch, best)
            print(f"   new best -> {best_path.relative_to(ROOT)}")
        else:
            bad += 1
            if a.patience and bad >= a.patience:
                print(f"no val improvement for {a.patience} epochs, stopping")
                break
    print(f"done in {(time.time() - t_start) / 60:.1f} min, best val mAP50-95 {best:.4f}")
    return str(best_path)


# ------------------------------------------------------------------- run ----
def run(weights: str, exp: str, note: str, device: str) -> dict:
    """Predict the test split, write results/<exp>/{preds,speed.json}, evaluate."""
    import torch

    model, ck = load_weights(weights, device)
    images = sorted((OUT / "test" / "images").glob("*.jpg"))
    out = RESULTS / exp / "preds"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    def one(img_path):
        img = load_image(img_path, ck["min_size"], ck["max_size"])
        return predict_rows(model, torch.from_numpy(img).permute(2, 0, 1).float() / 255, device)

    one(images[0])  # warm-up
    t = 0.0
    for img in images:
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()  # timed like the other experiments: read image + resize + predict
        rows = one(img)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t += time.perf_counter() - t0
        (out / f"{img.stem}.txt").write_text("".join(
            f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {s:.4f}\n" for c, x, y, w, h, s in rows))

    (RESULTS / exp / "speed.json").write_text(json.dumps({
        "fps": round(len(images) / t, 2), "imgsz": f"short side {ck['min_size']}, long side <= {ck['max_size']}",
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else device,
        "weights": str(Path(weights).resolve().relative_to(ROOT)).replace("\\", "/"),
        "best_epoch": ck["epoch"], "note": note}, indent=1) + "\n")
    return evaluate(exp)


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="train on data/pcb/train first")
    ap.add_argument("--weights", help="inference only: weights to evaluate (default weights/<exp>_best.pt)")
    ap.add_argument("--exp", default="E2_frcnn")
    ap.add_argument("--epochs", type=int, default=RECIPE["epochs"])
    ap.add_argument("--patience", type=int, default=RECIPE["patience"], help="0 = no early stopping")
    ap.add_argument("--batch", type=int, default=RECIPE["batch"])
    ap.add_argument("--lr", type=float, default=RECIPE["lr"], help="SGD learning rate")
    ap.add_argument("--min-size", type=int, default=RECIPE["min_size"], help="short image side after resize")
    ap.add_argument("--max-size", type=int, default=RECIPE["max_size"], help="cap on the long side")
    ap.add_argument("--default-anchors", action="store_true", help="torchvision's 32-512 px anchors")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fraction", type=float, default=1.0, help="use part of train/val (smoke test)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--note", default=None)
    a = ap.parse_args()

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    note = a.note or (f"Faster R-CNN R50-FPN v2 (COCO), short side {a.min_size}, "
                      f"{'default' if a.default_anchors else '16-256 px'} anchors, board-disjoint split, seed {SEED}")
    weights = train(a.exp, a, device) if a.train else (a.weights or str(ROOT / "weights" / f"{a.exp}_best.pt"))
    run(weights, a.exp, note, device)


if __name__ == "__main__":
    main()
