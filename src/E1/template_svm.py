"""E1: classify template-difference candidates with an SVM.

    uv run python -m E1.template_svm
"""
from __future__ import annotations

import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dataset.evaluate import RESULTS, evaluate, evaluate_dirs, iou, read_boxes
from dataset.prepare import CLASSES, OUT, SPLIT_FILE, SPLITS, board_of
from .template_features import extract_candidates

EXPERIMENT = "E1_template_svm"
BACKGROUND = len(CLASSES)


def image_pairs(split: str, stems: list[str]):
    templates = {}
    for stem in stems:
        board = board_of(stem)
        path = OUT / split / "images" / f"{stem}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Cannot read {path}. Run python -m dataset.prepare first.")
        if board not in templates:
            path = OUT / "templates" / f"{board}.JPG"
            template = cv2.imread(str(path))
            if template is None:
                raise FileNotFoundError(f"Cannot read reference image {path}")
            templates[board] = template
        yield stem, image, templates[board]


def normalized_boxes(boxes: np.ndarray, image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    start, end = boxes[:, :2], boxes[:, 2:]
    return np.column_stack(((start + end) / 2, end - start)) / [width, height, width, height]


def match_candidates(boxes: np.ndarray, gt: np.ndarray):
    overlaps = iou(boxes, gt[:, 1:5])
    nearest = overlaps.argmax(axis=1)
    best = overlaps[np.arange(len(boxes)), nearest]
    target = gt[nearest, 1:5]
    contained = (np.abs(boxes[:, :2] - target[:, :2]) <= target[:, 2:] / 2).all(axis=1)
    intersection = best * (boxes[:, 2:].prod(axis=1) + target[:, 2:].prod(axis=1)) / (1 + best)
    # Annotations enclose the change and may include considerable space around a tight proposal.
    positive = (best >= 0.5) | (contained & (intersection >= 0.7 * boxes[:, 2:].prod(axis=1)))
    background = (best < 0.1) & ~positive
    return nearest, best, positive, background


def train_variants(image, template, gt, augment):
    yield image, template, gt
    if augment:
        for axis, coordinate in ((1, 1), (0, 2)):
            flipped_gt = gt.copy()
            flipped_gt[:, coordinate] = 1.0 - flipped_gt[:, coordinate]
            yield cv2.flip(image, axis), cv2.flip(template, axis), flipped_gt
        yield cv2.convertScaleAbs(image, alpha=1.05), template, gt


def fit_svm(stems: list[str], augment: bool = False) -> tuple[CalibratedClassifierCV, np.ndarray]:
    features, labels, groups = [], [], []
    padding_samples = [[] for _ in CLASSES]
    for stem, image, template in image_pairs("train", stems):
        gt_path = OUT / "train" / "labels" / f"{stem}.txt"
        gt = read_boxes(gt_path)
        if not len(gt):
            raise ValueError(f"No training annotations in {gt_path}")
        for image_variant, template_variant, gt_variant in train_variants(image, template, gt, augment):
            boxes, candidates = extract_candidates(image_variant, template_variant)
            normalized = normalized_boxes(boxes, image_variant)
            nearest, overlap, positive, background = match_candidates(normalized, gt_variant)
            keep = positive | background
            classes = np.where(positive, gt_variant[nearest, 0], BACKGROUND).astype(int)
            features.append(candidates[keep])
            labels.append(classes[keep])
            groups.extend([board_of(stem)] * int(keep.sum()))
            # Estimate annotation padding from the strongest proposal for each labeled defect.
            for j in np.unique(nearest[positive]):
                options = np.flatnonzero(positive & (nearest == j))
                index = options[overlap[options].argmax()]
                delta = (gt_variant[j, 3:5] - normalized[index, 2:]) * image_variant.shape[1::-1]
                padding_samples[int(gt_variant[j, 0])].append(delta)

    x, y = np.concatenate(features), np.concatenate(labels)
    expected = np.arange(BACKGROUND + 1)
    folds = list(LeaveOneGroupOut().split(x, y, groups))
    for train, _ in folds:
        if not np.array_equal(np.unique(y[train]), expected):
            raise ValueError("SVM calibration needs examples of every defect and background across training boards")
    model = CalibratedClassifierCV(
        make_pipeline(StandardScaler(), SVC(C=3, class_weight="balanced")),
        cv=folds,
        ensemble=False,
    )
    model.fit(x, y)
    padding = np.array([np.median(samples, axis=0) for samples in padding_samples])
    counts = {name: int((y == cls).sum()) for cls, name in enumerate([*CLASSES, "background"])}
    print(f"Fit SVM on {len(y)} candidates from {len(stems)} training images: {counts}", flush=True)
    return model, padding


def write_predictions(model: CalibratedClassifierCV, padding: np.ndarray, split: str,
                      stems: list[str], folder: Path) -> float:
    folder.mkdir(parents=True, exist_ok=True)
    elapsed = 0.0
    foreground = model.classes_ != BACKGROUND
    for stem, image, template in image_pairs(split, stems):
        start = perf_counter()
        boxes, features = extract_candidates(image, template)
        predictions = np.empty((0, 6))
        if len(boxes):
            scores = model.predict_proba(features)[:, foreground]
            best = scores.argmax(axis=1)
            classes = model.classes_[foreground][best]
            centers = (boxes[:, :2] + boxes[:, 2:]) / 2
            half_sizes = np.maximum(1, boxes[:, 2:] - boxes[:, :2] + padding[classes]) / 2
            adjusted = np.column_stack((centers - half_sizes, centers + half_sizes))
            adjusted = np.clip(adjusted, 0, [*image.shape[1::-1], *image.shape[1::-1]])
            predictions = np.column_stack((
                classes, normalized_boxes(adjusted, image), scores[np.arange(len(boxes)), best],
            ))
        elapsed += perf_counter() - start
        np.savetxt(folder / f"{stem}.txt", predictions, fmt=["%d", *["%.8f"] * 5])
    return len(stems) / elapsed


def main(augment: bool = False):
    cv2.setNumThreads(4)
    split = json.loads(SPLIT_FILE.read_text())
    for name in SPLITS:
        expected = set(split[name])
        for folder, pattern in (("images", "*.jpg"), ("labels", "*.txt")):
            path = OUT / name / folder
            if {file.stem for file in path.glob(pattern)} != expected:
                raise ValueError(f"{path} does not match the shared split. Run python -m dataset.prepare first.")
    print(f"Extracting candidates from {len(split['train'])} training images", flush=True)
    model, padding = fit_svm(split["train"], augment=augment)
    result = RESULTS / (EXPERIMENT + "_augmented" if augment else EXPERIMENT)
    with TemporaryDirectory() as tmp:
        folder = result / "val_preds" if augment else Path(tmp)
        write_predictions(model, padding, "val", split["val"], folder)
        val = evaluate_dirs(folder, OUT / "val" / "labels")["overall"]
        print(f"Validation: mAP50={val['map50']:.3f} mAP50-95={val['map50_95']:.3f}", flush=True)

    fps = write_predictions(model, padding, "test", split["test"], result / "preds")
    cpu = platform.processor() or platform.machine()
    speed = {
        "fps": round(fps, 2),
        "note": f"CPU ({cpu}); 4 OpenCV threads; differencing through scoring, after image decoding.",
    }
    (result / "speed.json").write_text(json.dumps(speed, indent=2) + "\n")
    evaluate(result.name)


if __name__ == "__main__":
    main()
