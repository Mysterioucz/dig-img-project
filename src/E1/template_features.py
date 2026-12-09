"""Find changed copper regions and describe their shape, contrast, and surroundings."""
from __future__ import annotations

import cv2
import numpy as np

from dataset.preprocess import align

FEATURE_COUNT = 21
_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_CONTACT = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))


def _alignment_error(image: np.ndarray, template: np.ndarray, valid: np.ndarray | None = None) -> float:
    size = (max(1, image.shape[1] // 8), max(1, image.shape[0] // 8))
    test = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    ref = cv2.resize(template, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    delta = test - ref
    if valid is not None:
        delta = delta[cv2.resize(valid, size, interpolation=cv2.INTER_AREA) == 255]
    delta = delta.reshape(-1, 3)
    if not len(delta):
        return np.inf
    return float(np.abs(delta - delta.mean(axis=0)).mean())


def _reference_in_image_frame(image: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    same_size = image.shape == template.shape
    error = _alignment_error(image, template) if same_size else np.inf
    # The original PCB_DATASET images share their template's pixel grid.
    if error < 3:
        return template, None
    try:
        reference, transform, inliers = align(template, image)
    except (ValueError, cv2.error) as exc:
        if same_size:
            return template, None
        raise ValueError("could not align template to image") from exc
    template_mask = np.full(template.shape[:2], 255, dtype=np.uint8)
    valid = cv2.warpPerspective(template_mask, transform, image.shape[1::-1])
    valid = cv2.erode((valid == 255).astype(np.uint8) * 255, _CLOSE)
    if inliers >= 12 and _alignment_error(image, reference, valid) < 0.85 * error:
        return reference, valid
    if same_size:
        return template, None
    raise ValueError("could not verify template alignment")


def _copper_context(copper: np.ndarray, core: np.ndarray, ring: np.ndarray) -> tuple[float, float, int]:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(copper.astype(np.uint8), connectivity=8)
    touched = np.unique(labels[core | ring])
    return (
        float(copper[core].mean()),
        float(copper[ring].mean()) if ring.any() else 0.0,
        int(np.count_nonzero((touched > 0) & (stats[touched, cv2.CC_STAT_AREA] >= 10))),
    )


def _describe(image, template, magnitude, contour, x, y, w, h, area) -> list[float]:
    pad = max(10, min(max(w, h), 90))
    left, top = max(0, x - pad), max(0, y - pad)
    roi = np.s_[top : y + h + pad, left : x + w + pad]
    test, ref = image[roi], template[roi]
    changed = np.zeros(test.shape[:2], dtype=np.uint8)
    cv2.drawContours(changed, [contour], -1, 255, cv2.FILLED, offset=(-left, -top))
    core = changed > 0
    ring = (cv2.dilate(changed, _CONTACT) > 0) & ~core

    side_a, side_b = sorted(cv2.minAreaRect(contour)[1])
    perimeter = cv2.arcLength(contour, True)
    gray_test = cv2.GaussianBlur(cv2.cvtColor(test, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    gray_ref = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    copper_threshold, _ = cv2.threshold(gray_ref, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    green_change = test[..., 1][core].astype(np.float32) - ref[..., 1][core]
    strength = magnitude[roi][core]
    ref_ring = gray_ref[ring].mean() if ring.any() else gray_ref.mean()
    test_ring = gray_test[ring].mean() if ring.any() else gray_test.mean()
    return [
        np.log1p(area), np.log1p(side_a), np.log1p(side_b), side_a / max(side_b, 1),
        area / (w * h), area / max(side_a * side_b, 1),
        (4 * np.pi * area) / max(perimeter**2, 1), area / max(cv2.contourArea(cv2.convexHull(contour)), 1),
        green_change.mean(), green_change.std(), (green_change > 0).mean(),
        gray_ref[core].mean() - ref_ring, gray_test[core].mean() - test_ring,
        strength.mean(), strength.max(),
        *_copper_context(gray_ref > copper_threshold, core, ring),
        *_copper_context(gray_test > copper_threshold, core, ring),
    ]


def extract_candidates(image: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return tight XYXY boxes in the original image frame and one feature row per box."""
    reference, valid = _reference_in_image_frame(image, template)
    blue, green, red = cv2.split(cv2.absdiff(image, reference))
    magnitude = cv2.GaussianBlur(cv2.max(cv2.max(blue, green), red), (3, 3), 0)
    sample = magnitude[::8, ::8].astype(np.float32)
    center = np.median(sample)
    threshold = max(10, center + 6 * np.median(np.abs(sample - center)))
    _, mask = cv2.threshold(magnitude, threshold, 255, cv2.THRESH_BINARY)
    if valid is not None:
        mask = cv2.bitwise_and(mask, valid)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes, features = [], []
    max_side = max(80, 0.15 * min(image.shape[:2]))
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        if area < 25 or max(w, h) > max_side:
            continue
        boxes.append((x, y, x + w, y + h))
        features.append(_describe(image, reference, magnitude, contour, x, y, w, h, area))
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4), np.asarray(features, dtype=np.float32).reshape(-1, FEATURE_COUNT)
