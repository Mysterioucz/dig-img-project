"""E2 RT-DETR with SAHI-style tiling: train on tile crops, stitch predictions on full test boards.

    uv run python -m dataset.rtdetr_tiled --prepare-only
    uv run python -m dataset.rtdetr_tiled --train
    uv run python -m dataset.rtdetr_tiled --weights weights/E2_rtdetr_tiled_best.pt --exp E2_rtdetr_tiled
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from .evaluate import RESULTS, evaluate
from .prepare import CLASSES, OUT, ROOT, SEED
from .preprocess import AUGMENT
from .rtdetr import (
    DEFAULT_MODEL,
    RTDETR_AUG_OVERRIDES,
    RTDETR_RECIPE,
    default_batch,
    default_device,
    format_pred_lines,
)

DEFAULT_EXP = "E2_rtdetr_tiled"
TILED_ROOT = ROOT / "data" / "pcb_tiled"


def enhance_frequency_aware(
    img: np.ndarray,
    clip: float = 2.0,
    tile: int = 8,
    sigma: float = 1.5,
    alpha: float = 0.6,
) -> np.ndarray:
    """Input-level frequency-aware DIP enhancement on LAB-L (CLAHE + Gaussian high-pass unsharp boost).

    Preserves 3-channel natural RGB/BGR appearance for pretrained RT-DETR-L weights while boosting
    high-frequency copper-track edges and micro-defects (mouse_bite, spur, open_circuit, short).
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(lab[..., 0])
    l_f = l_ch.astype(np.float32)
    low_freq = cv2.GaussianBlur(l_f, (0, 0), sigmaX=sigma)
    high_freq = l_f - low_freq
    lab[..., 0] = np.clip(l_f + alpha * high_freq, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def compute_tile_grid(
    width: int, height: int, tile_size: int = 640, overlap: float = 0.2,
) -> list[tuple[int, int, int, int]]:
    """Return (x1, y1, x2, y2) tile boxes covering the full image."""
    stride = int(round(tile_size * (1.0 - overlap)))
    if stride < 1:
        stride = 1

    def start_coords(extent: int) -> list[int]:
        if extent <= tile_size:
            return [0]
        coords = list(range(0, extent - tile_size + 1, stride))
        last = max(0, extent - tile_size)
        if last not in coords:
            coords.append(last)
        seen: set[int] = set()
        out: list[int] = []
        for c in coords:
            if c not in seen:
                seen.add(c)
                out.append(c)
        return out

    boxes: list[tuple[int, int, int, int]] = []
    for y1 in start_coords(height):
        y2 = y1 + tile_size if height >= tile_size else height
        for x1 in start_coords(width):
            x2 = x1 + tile_size if width >= tile_size else width
            boxes.append((x1, y1, x2, y2))
    return boxes


def _yolo_to_xyxy(cxcywh: np.ndarray, w: int, h: int) -> np.ndarray:
    if len(cxcywh) == 0:
        return np.zeros((0, 4))
    cx, cy, bw, bh = cxcywh[:, 0], cxcywh[:, 1], cxcywh[:, 2], cxcywh[:, 3]
    x1 = (cx - bw / 2) * w
    y1 = (cy - bh / 2) * h
    x2 = (cx + bw / 2) * w
    y2 = (cy + bh / 2) * h
    return np.stack([x1, y1, x2, y2], axis=1)


def _clip_boxes_to_tile(
    boxes_xyxy: np.ndarray,
    cls_ids: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    min_vis: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip full-image pixel boxes to tile; filter by visibility and min size."""
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    tx1, ty1, tx2, ty2 = float(x1), float(y1), float(x2), float(y2)
    tw, th = tx2 - tx1, ty2 - ty1
    clipped = boxes_xyxy.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], tx1, tx2)
    clipped[:, 1] = np.clip(clipped[:, 1], ty1, ty2)
    clipped[:, 2] = np.clip(clipped[:, 2], tx1, tx2)
    clipped[:, 3] = np.clip(clipped[:, 3], ty1, ty2)
    ow = np.maximum(boxes_xyxy[:, 2] - boxes_xyxy[:, 0], 0.0)
    oh = np.maximum(boxes_xyxy[:, 3] - boxes_xyxy[:, 1], 0.0)
    orig_area = ow * oh
    cw = np.maximum(clipped[:, 2] - clipped[:, 0], 0.0)
    ch = np.maximum(clipped[:, 3] - clipped[:, 1], 0.0)
    clip_area = cw * ch
    vis = np.divide(clip_area, orig_area + 1e-12, out=np.zeros_like(clip_area), where=orig_area > 0)
    keep = (vis >= min_vis) & (cw >= 4) & (ch >= 4)
    clipped[:, 0] -= tx1
    clipped[:, 1] -= ty1
    clipped[:, 2] -= tx1
    clipped[:, 3] -= ty1
    return clipped[keep], cls_ids[keep]


def _read_yolo_label(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        parts = [float(v) for v in line.split()]
        rows.append(parts[:5])
    if not rows:
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    arr = np.array(rows)
    return arr[:, 1:5], arr[:, 0].astype(int)


def _labels_to_lines(cls_ids: np.ndarray, boxes_xyxy: np.ndarray, tw: int, th: int) -> str:
    lines = []
    for c, (bx1, by1, bx2, by2) in zip(cls_ids, boxes_xyxy):
        w, h = bx2 - bx1, by2 - by1
        cx = (bx1 + bx2) / 2 / tw
        cy = (by1 + by2) / 2 / th
        lines.append(f"{int(c)} {cx:.6f} {cy:.6f} {w / tw:.6f} {h / th:.6f}\n")
    return "".join(lines)


def build_tiled_dataset(
    src_root: Path = OUT,
    dst_root: Path = TILED_ROOT,
    tile_size: int = 640,
    overlap: float = 0.2,
    min_vis: float = 0.5,
    neg_ratio: float = 0.25,
    seed: int = SEED,
    dip: bool = True,
) -> Path:
    """Slice train/val into fixed-size tiles with YOLO labels; test path stays on full src_root."""
    if dst_root.exists():
        shutil.rmtree(dst_root)

    splits_build = ("train", "val")

    for split in splits_build:
        img_dir = src_root / split / "images"
        if not img_dir.is_dir():
            continue
        for d in ("images", "labels"):
            (dst_root / split / d).mkdir(parents=True, exist_ok=True)

        n_pos = 0
        neg_meta: list[tuple[Path, int, int, int, int, int]] = []

        for img_path in sorted(img_dir.glob("*.jpg")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            label_path = src_root / split / "labels" / f"{img_path.stem}.txt"
            yolo_wh, cls_ids = _read_yolo_label(label_path)
            boxes_xyxy = _yolo_to_xyxy(yolo_wh, w, h)

            for ti, (x1, y1, x2, y2) in enumerate(compute_tile_grid(w, h, tile_size, overlap)):
                clipped, kept_cls = _clip_boxes_to_tile(boxes_xyxy, cls_ids, x1, y1, x2, y2, min_vis)
                if len(kept_cls):
                    crop = img[y1:y2, x1:x2]
                    if dip:
                        crop = enhance_frequency_aware(crop)
                    stem = f"{img_path.stem}_t{ti:04d}"
                    label_text = _labels_to_lines(kept_cls, clipped, x2 - x1, y2 - y1)
                    cv2.imwrite(str(dst_root / split / "images" / f"{stem}.jpg"), crop)
                    (dst_root / split / "labels" / f"{stem}.txt").write_text(label_text)
                    n_pos += 1
                else:
                    neg_meta.append((img_path, ti, x1, y1, x2, y2))

        rng = random.Random(seed if split == "train" else seed + 1)
        n_neg = round(n_pos * neg_ratio) if neg_ratio > 0 else 0
        if n_neg > len(neg_meta):
            n_neg = len(neg_meta)
        chosen_neg = rng.sample(neg_meta, n_neg) if n_neg else []
        chosen_neg.sort(key=lambda t: (t[0], t[1]))

        cached_path: Path | None = None
        cached_img: np.ndarray | None = None
        for img_path, ti, x1, y1, x2, y2 in chosen_neg:
            if img_path != cached_path:
                cached_img = cv2.imread(str(img_path))
                cached_path = img_path
            if cached_img is None:
                continue
            crop = cached_img[y1:y2, x1:x2]
            if dip:
                crop = enhance_frequency_aware(crop)
            stem = f"{img_path.stem}_t{ti:04d}"
            cv2.imwrite(str(dst_root / split / "images" / f"{stem}.jpg"), crop)
            (dst_root / split / "labels" / f"{stem}.txt").write_text("")
        print(f"tiled {split}: {n_pos} pos + {len(chosen_neg)} neg = {n_pos + len(chosen_neg)} tiles (dip={dip})", flush=True)

    test_images = src_root / "test" / "images"
    (dst_root / "data.yaml").write_text(
        f"path: {dst_root}\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"test: {test_images}\n"
        f"nc: {len(CLASSES)}\n"
        f"names: {CLASSES}\n"
    )
    return dst_root / "data.yaml"


def train(
    device: str,
    exp: str,
    model_name: str,
    data_yaml: Path,
    overrides: dict,
) -> str:
    from ultralytics import RTDETR

    cfg = {**AUGMENT, **RTDETR_AUG_OVERRIDES, **RTDETR_RECIPE, **overrides}
    if "batch" not in overrides:
        cfg["batch"] = default_batch(device)
    r = RTDETR(model_name).train(
        data=str(data_yaml),
        device=device,
        seed=SEED,
        deterministic=True,
        project=str(ROOT / "runs"),
        name=exp,
        exist_ok=True,
        **cfg,
    )
    best = ROOT / "weights" / f"{exp}_best.pt"
    best.parent.mkdir(exist_ok=True)
    shutil.copy2(r.save_dir / "weights" / "best.pt", best)
    log = r.save_dir / "results.csv"
    if log.exists():
        dest = RESULTS / exp
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(log, dest / "train_log.csv")
    return str(best)


def _box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-12)


def merge_tile_boxes(
    boxes_xyxy: np.ndarray,
    cls_ids: np.ndarray,
    confs: np.ndarray,
    iou_thres: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Class-aware greedy NMS on full-image xyxy boxes (uses torchvision batched_nms when available)."""
    n = len(boxes_xyxy)
    if n == 0:
        return boxes_xyxy, cls_ids, confs
    try:
        import torch
        from torchvision.ops import batched_nms

        keep = batched_nms(
            torch.as_tensor(boxes_xyxy, dtype=torch.float32),
            torch.as_tensor(confs, dtype=torch.float32),
            torch.as_tensor(cls_ids, dtype=torch.int64),
            iou_thres,
        ).numpy()
        return boxes_xyxy[keep], cls_ids[keep], confs[keep]
    except Exception:
        pass

    keep_all: list[int] = []
    for c in np.unique(cls_ids):
        mask = np.where(cls_ids == c)[0]
        b = boxes_xyxy[mask]
        s = confs[mask]
        order = np.argsort(-s, kind="stable")
        x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        while order.size > 0:
            i = order[0]
            keep_all.append(int(mask[i]))
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / (areas[i] + areas[rest] - inter + 1e-12)
            order = rest[iou < iou_thres]
    idx = np.array(keep_all, dtype=int)
    idx = idx[np.argsort(-confs[idx], kind="stable")]
    return boxes_xyxy[idx], cls_ids[idx], confs[idx]


def _predict_image_tiled(
    model,
    img: np.ndarray,
    tile_size: int,
    overlap: float,
    batch_tiles: int,
    device: str | None,
    predict_kw: dict,
    dip: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    grid = compute_tile_grid(w, h, tile_size, overlap)
    all_boxes: list[np.ndarray] = []
    all_cls: list[np.ndarray] = []
    all_conf: list[np.ndarray] = []

    for start in range(0, len(grid), batch_tiles):
        chunk = grid[start : start + batch_tiles]
        crops = [
            enhance_frequency_aware(img[y1:y2, x1:x2]) if dip else img[y1:y2, x1:x2]
            for x1, y1, x2, y2 in chunk
        ]
        results = model.predict(crops, conf=0.001, **predict_kw)
        for (x1, y1, x2, y2), r in zip(chunk, results):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy().copy()
            xyxy[:, [0, 2]] += x1
            xyxy[:, [1, 3]] += y1
            all_boxes.append(xyxy)
            all_cls.append(r.boxes.cls.cpu().numpy())
            all_conf.append(r.boxes.conf.cpu().numpy())

    if not all_boxes:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))
    boxes = np.concatenate(all_boxes)
    cls_ids = np.concatenate(all_cls)
    confs = np.concatenate(all_conf)
    return boxes, cls_ids, confs


def _xyxy_to_xywhn(boxes_xyxy: np.ndarray, w: int, h: int) -> list[tuple[float, float, float, float]]:
    out = []
    for x1, y1, x2, y2 in boxes_xyxy:
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        cx = (x1 + x2) / 2 / w
        cy = (y1 + y2) / 2 / h
        out.append((cx, cy, bw, bh))
    return out


def run(
    weights: str,
    exp: str,
    tile_size: int,
    overlap: float,
    nms_iou: float,
    note: str,
    device: str | None = None,
    batch_tiles: int = 16,
    dip: bool = True,
) -> dict:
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

    predict_kw = dict(imgsz=tile_size, verbose=False)
    if device is not None:
        predict_kw["device"] = device

    if images:
        warm = cv2.imread(str(images[0]))
        assert warm is not None
        _predict_image_tiled(model, warm, tile_size, overlap, batch_tiles, device, predict_kw, dip=dip)

    t = 0.0
    for img_path in images:
        img = cv2.imread(str(img_path))
        assert img is not None
        t0 = time.perf_counter()
        boxes, cls_ids, confs = _predict_image_tiled(
            model, img, tile_size, overlap, batch_tiles, device, predict_kw, dip=dip)
        boxes, cls_ids, confs = merge_tile_boxes(boxes, cls_ids, confs, iou_thres=nms_iou)
        t += time.perf_counter() - t0
        ih, iw = img.shape[:2]
        xywhn = _xyxy_to_xywhn(boxes, iw, ih)
        lines = format_pred_lines(xywhn, cls_ids.tolist(), confs.tolist(), cls_map)
        (out / f"{img_path.stem}.txt").write_text(lines)

    fps = round(len(images) / t, 2) if t > 0 else 0.0
    (RESULTS / exp / "speed.json").write_text(
        json.dumps(
            {
                "fps": fps,
                "imgsz": tile_size,
                "tile_size": tile_size,
                "overlap": overlap,
                "nms_iou": nms_iou,
                "dip": dip,
                "device": str(model.device),
                "weights": str(Path(weights).resolve().relative_to(ROOT)),
                "note": note,
            },
            indent=1,
        )
        + "\n"
    )
    return evaluate(exp)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="build tiled dataset, train RT-DETR, then evaluate")
    ap.add_argument("--prepare-only", action="store_true", help="only build data/pcb_tiled from data/pcb")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"pretrained checkpoint (default {DEFAULT_MODEL})")
    ap.add_argument("--epochs", type=int, help="override recipe default 50")
    ap.add_argument("--patience", type=int, help="override recipe default 0")
    ap.add_argument("--tile-size", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--neg-ratio", type=float, default=0.25)
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument(
        "--dip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply input-level frequency-aware DIP enhancement (LAB-L CLAHE + high-pass boost) to tiles",
    )
    ap.add_argument("--batch", type=int, help="override training batch")
    ap.add_argument("--lr0", type=float, help="optional initial learning rate")
    ap.add_argument("--device", default=None, help="0 / mps / cpu (default: best available)")
    ap.add_argument("--weights", help="inference only: weights path (default weights/<exp>_best.pt)")
    ap.add_argument("--exp", default=DEFAULT_EXP)
    ap.add_argument(
        "--note",
        default="RT-DETR-L tiled (SAHI 640x640, 20% overlap) + frequency-aware DIP (CLAHE+HP), 50 ep, board-disjoint test, seed 42",
    )
    return ap


def main():
    a = build_parser().parse_args()
    device = a.device or default_device()
    overrides = {
        k: v
        for k, v in (
            ("epochs", a.epochs),
            ("patience", a.patience),
            ("imgsz", a.tile_size),
            ("batch", a.batch),
            ("lr0", a.lr0),
        )
        if v is not None
    }

    if a.prepare_only or a.train:
        data_yaml = build_tiled_dataset(
            tile_size=a.tile_size,
            overlap=a.overlap,
            neg_ratio=a.neg_ratio,
            dip=a.dip,
        )
    else:
        data_yaml = TILED_ROOT / "data.yaml"

    if a.prepare_only:
        print(f"tiled dataset: {data_yaml}")
        return

    if a.train:
        weights = train(device, a.exp, a.model, data_yaml, overrides)
    else:
        weights = a.weights or str(ROOT / "weights" / f"{a.exp}_best.pt")

    run(
        weights,
        a.exp,
        a.tile_size,
        a.overlap,
        a.nms_iou,
        a.note,
        device,
        dip=a.dip,
    )


if __name__ == "__main__":
    main()