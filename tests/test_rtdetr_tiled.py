"""Unit tests for tiled RT-DETR helpers (no GPU or Kaggle download)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from dataset.prepare import CLASSES
from dataset.rtdetr_tiled import build_tiled_dataset, compute_tile_grid, merge_tile_boxes


def _pixel_covered(width: int, height: int, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    cov = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        cov[y1:y2, x1:x2] = True
    return cov


def test_compute_tile_grid_large_non_divisible():
    w, h, ts, ov = 3034, 1586, 640, 0.2
    grid = compute_tile_grid(w, h, tile_size=ts, overlap=ov)
    stride = int(round(ts * (1.0 - ov)))
    assert stride == 512
    # last snap positions
    xs = sorted({b[0] for b in grid})
    ys = sorted({b[1] for b in grid})
    assert xs[-1] == w - ts
    assert ys[-1] == h - ts
    for x1, y1, x2, y2 in grid:
        assert x2 - x1 == ts and y2 - y1 == ts
    assert _pixel_covered(w, h, grid).all()


def test_compute_tile_grid_small_image():
    w, h, ts = 400, 300, 640
    grid = compute_tile_grid(w, h, tile_size=ts, overlap=0.2)
    assert grid == [(0, 0, w, h)]
    assert _pixel_covered(w, h, grid).all()


def test_compute_tile_grid_dedupes_last_snap():
    # width where stride grid already lands on last position
    ts, ov = 640, 0.2
    stride = int(round(ts * (1.0 - ov)))
    w = ts + stride  # only two x starts: 0 and w - ts
    grid = compute_tile_grid(w, 800, tile_size=ts, overlap=ov)
    xs = sorted({b[0] for b in grid})
    assert xs == [0, w - ts]


def _write_synth_dataset(root: Path, w: int, h: int) -> None:
    """One train image with a box spanning the centre (easy to clip across tiles)."""
    for split in ("train", "val"):
        for d in ("images", "labels"):
            (root / split / d).mkdir(parents=True, exist_ok=True)
    img = np.full((h, w, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(root / "train" / "images" / "brd_img.jpg"), img)
    cv2.imwrite(str(root / "val" / "images" / "brd_img.jpg"), img)
    # class 0 box: centre 50% x 50% of image
    (root / "train" / "labels" / "brd_img.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    (root / "val" / "labels" / "brd_img.txt").write_text("")
    (root / "test" / "images").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "test" / "images" / "hold.jpg"), img)
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n"
    )


def test_build_tiled_dataset_clipping_min_vis_and_neg_sampling(tmp_path):
    w, h = 1000, 800
    src = tmp_path / "pcb"
    dst = tmp_path / "pcb_tiled"
    _write_synth_dataset(src, w, h)

    yaml_path = build_tiled_dataset(
        src_root=src,
        dst_root=dst,
        tile_size=400,
        overlap=0.2,
        min_vis=0.5,
        neg_ratio=0.25,
        seed=42,
    )
    assert yaml_path == dst / "data.yaml"
    text = yaml_path.read_text()
    assert "train/images" in text and str(src / "test" / "images") in text

    train_labels = sorted((dst / "train" / "labels").glob("*.txt"))
    train_imgs = sorted((dst / "train" / "images").glob("*.jpg"))
    assert len(train_labels) == len(train_imgs)

    pos = [p for p in train_labels if p.read_text().strip()]
    neg = [p for p in train_labels if not p.read_text().strip()]
    assert len(pos) >= 1
    assert len(neg) == round(len(pos) * 0.25)

    # Re-run with same seed -> same train tile count and same neg count
    dst2 = tmp_path / "pcb_tiled2"
    build_tiled_dataset(src_root=src, dst_root=dst2, tile_size=400, overlap=0.2, neg_ratio=0.25, seed=42)
    stems1 = sorted(p.stem for p in (dst / "train" / "images").glob("*.jpg"))
    stems2 = sorted(p.stem for p in (dst2 / "train" / "images").glob("*.jpg"))
    assert stems1 == stems2

    # min_vis: box mostly outside a tile -> dropped there, kept where >= 0.5 visible
    clip_src = tmp_path / "pcb_clip"
    _write_synth_dataset(clip_src, 600, 400)
    # pixel box ~[382, 150, 418, 250] — left tile (0..400) sees only ~18/36 width (0.5 vis threshold)
    (clip_src / "train" / "labels" / "brd_img.txt").write_text("0 0.667 0.5 0.06 0.25\n")
    clip_dst = tmp_path / "pcb_clip_tiled"
    build_tiled_dataset(
        src_root=clip_src, dst_root=clip_dst, tile_size=400, overlap=0.0, min_vis=0.5, neg_ratio=0.0,
    )
    label_paths = list((clip_dst / "train" / "labels").glob("*.txt"))
    nonempty = [p.read_text().strip() for p in label_paths if p.read_text().strip()]
    # Two spatial tiles touch this box; only the one with >= 50% visibility is kept as positive.
    assert len(nonempty) == 1
    assert len(label_paths) == 1


def test_merge_tile_boxes_class_aware():
    # Same class, high overlap -> keep highest conf only
    boxes = np.array(
        [
            [0, 0, 100, 100],
            [10, 10, 110, 110],
            [0, 0, 100, 100],
            [200, 200, 300, 300],
        ],
        dtype=float,
    )
    cls = np.array([0, 0, 1, 0], dtype=int)
    conf = np.array([0.9, 0.7, 0.85, 0.6], dtype=float)
    b, c, s = merge_tile_boxes(boxes, cls, conf, iou_thres=0.5)
    assert len(b) == 3
    kept_cls = set(c.tolist())
    assert kept_cls == {0, 1}
    # class 0 overlapping pair kept 0.9 not 0.7
    assert 0.7 not in s
    assert 0.9 in s and 0.6 in s and 0.85 in s