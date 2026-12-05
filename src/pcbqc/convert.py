"""Helpers to turn dataset annotations and model outputs into the contract format."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence

import numpy as np

from .schema import Detection


def from_yolo_txt(path: str | Path, image_size: Sequence[int],
                  class_names: Sequence[str]) -> list[Detection]:
    """YOLO label file (class cx cy w h [conf], all normalised 0-1) -> Detections.

    class_names maps YOLO class index -> contract label, e.g.
    ["missing_hole", "mouse_bite", ...]. Check the order against your data.yaml.
    """
    H, W = image_size
    dets: list[Detection] = []
    p = Path(path)
    if not p.exists():
        return dets  # no file = no objects in YOLO convention
    for line in p.read_text().split("\n"):
        parts = line.split()
        if not parts:
            continue
        cls, cx, cy, w, h = int(parts[0]), *map(float, parts[1:5])
        score = float(parts[5]) if len(parts) > 5 else 1.0
        dets.append(Detection(
            bbox=[(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H],
            label=class_names[cls], score=score))
    return dets


def from_voc_xml(path: str | Path, label_map: dict[str, str] | None = None
                 ) -> tuple[list[int], list[Detection]]:
    """Pascal VOC XML -> ([H, W], Detections). label_map renames dataset labels,
    e.g. {"Missing_hole": "missing_hole"}; default lowercases the name."""
    root = ET.parse(path).getroot()
    size = root.find("size")
    H, W = int(size.findtext("height")), int(size.findtext("width"))
    dets = []
    for obj in root.iter("object"):
        name = obj.findtext("name").strip()
        label = (label_map or {}).get(name, name.lower())
        bb = obj.find("bndbox")
        dets.append(Detection(
            bbox=[float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")],
            label=label, score=1.0))
    return [H, W], dets


def from_ultralytics(result, class_names: Sequence[str]) -> list[Detection]:
    """One ultralytics Results object (from model.predict) -> Detections.
    Ultralytics already returns boxes in original image coords (letterbox undone)."""
    boxes = result.boxes
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    return [Detection(bbox=b.tolist(), label=class_names[c], score=float(s))
            for b, s, c in zip(xyxy, conf, cls)]


def unwarp_bbox(bbox: Sequence[float], H_img_to_tpl: np.ndarray) -> list[float]:
    """Map a bbox found in TEMPLATE coordinates back to the ORIGINAL image.

    H_img_to_tpl is the homography you used to warp the test image onto the
    template (e.g. from ORB + cv2.findHomography). We invert it, push the 4
    corners through, and take the axis-aligned box around them.
    """
    Hinv = np.linalg.inv(H_img_to_tpl)
    x1, y1, x2, y2 = bbox
    pts = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], float).T
    q = Hinv @ pts
    q = q[:2] / q[2]
    return [float(q[0].min()), float(q[1].min()), float(q[0].max()), float(q[1].max())]


def mask_to_detections(mask: np.ndarray, label: str, min_area: int = 0,
                       score_fn=None) -> list[Detection]:
    """Binary mask (e.g. after morphology) -> one Detection per connected component.

    score_fn(stats_row, component_mask) -> float in [0, 1]. Give classical methods
    a real score if you can (e.g. mean |diff| inside the blob / 255); a constant
    1.0 makes AP collapse to a single precision/recall point.
    """
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        s = 1.0 if score_fn is None else float(np.clip(score_fn(stats[i], lab == i), 0, 1))
        out.append(Detection(bbox=[float(x), float(y), float(x + w), float(y + h)],
                             label=label, score=s))
    return out
