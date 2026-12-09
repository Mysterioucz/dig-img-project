# PCB copper-track defect detection

Classical image processing vs deep learning on the Kaggle PCB_DATASET (6 defect classes)

## Setup

```bash
uv sync
uv run python -m dataset.prepare    # downloads PCB_DATASET (~1.9 GB, kagglehub) -> data/pcb/
uv run python -m dataset.explore    # dataset stats + figures -> results/dataset/
uv run python -m dataset.preprocess # image-processing figures -> results/preprocess/
uv run pytest
```

`data/pcb/` is YOLO format: `data.yaml`, `{train,val,test}/{images,labels}` and `templates/`
(defect-free boards for the classical method). The template for `05_short_03.jpg` is `templates/05.JPG`.

**Split (fixed, do not change):** `data/splits.json`, board-disjoint, seed 42. All images of a board
are in a single split, so test boards are never seen in training.

| split | boards | images | boxes |
|---|---|---|---|
| train | 01 04 07 09 12 | 420 | 1624 |
| val | 08 11 | 120 | 601 |
| test | 05 06 10 | 153 | 728 |

Class ids: `0 missing_hole, 1 mouse_bite, 2 open_circuit, 3 short, 4 spur, 5 spurious_copper`.

## Running an experiment (E0–E3): the shared contract

Run your method on `data/pcb/test/images` and write:

- `results/<EXP>/preds/<image_stem>.txt`: one line per box, `cls cx cy w h conf`, normalised 0–1
  (YOLO style). Classical methods without a score write `conf = 1.0`. An image with no boxes can have no file.
- `results/<EXP>/speed.json`: `{"fps": 12.3, "note": "short description"}`

Then:

```bash
uv run python -m dataset.evaluate <EXP>      # -> results/<EXP>/metrics.json + confusion matrix + P/R/F1/PR curves
uv run python -m dataset.evaluate --table    # -> results/comparison.csv / comparison.png
```

Metrics are the same as the reference repo's README: P, R, F1, mAP50, mAP75 and mAP50-95, per class and overall, plus
`confusion_matrix(_normalized).png` and `P_curve`, `R_curve`, `F1_curve` and `PR_curve.png`. A prediction is a TP if its class matches and
IoU ≥ t (greedy by confidence). P/R/F1 are taken at IoU 0.5 and the max-F1 confidence threshold, the same as Ultralytics' `val`.
The confusion matrix uses conf > 0.25.

## E0 baseline

E0 = the reference repo's training recipe (YOLO11n, stage 1 of its `modelling_copper_track.ipynb`), re-trained on **our** train
split with seed 42. We don't use the repo's released weights as the baseline: its image-level split can't be reproduced, and it trained on our test boards.

```bash
uv run python -m dataset.baseline --train            # GPU/Colab or Apple MPS; -> weights/E0_best.pt + results/E0/
uv run python -m dataset.baseline --train --patience 0 --exp E0_full50   # same, all 50 epochs
# reference only (leaked upper bound): the repo's released weights
cp ../pcb-fault-detection/pcb-defect-detection/yolo11n_model_copper_track.pt weights/
uv run python -m dataset.baseline --weights weights/yolo11n_model_copper_track.pt --exp E0_repo_640 --note "released weights, leaked"
```

## Image processing (shared): `dataset.preprocess`

```python
from dataset.preprocess import align, clahe, add_gaussian, add_salt_pepper, median, bilateral, AUGMENT
aligned, H, n_inliers = align(img, template)   # ORB + RANSAC homography (E1)
model.train(..., **AUGMENT)                    # training augmentation (E2)
noisy = add_gaussian(img, 15); clean = bilateral(noisy)   # E3
```

## E1 template differencing + SVM

Run `uv run python -m E1.template_svm` after dataset preparation. It extracts candidate boxes from
differences against the clean templates, fits and calibrates the SVM on the training boards, and
checks the validation split before writing test predictions and metrics to `results/E1_template_svm/`.

Run `uv run python -m E1.template_svm_augmented` for a separate train-only augmentation
experiment. Each training example contributes its original image pair, a paired horizontal flip,
a paired vertical flip, and a 5% brighter defective image with unchanged reference. Boxes follow
the flips; calibration remains grouped by the original board. Validation and test images remain
unchanged. Outputs, including validation predictions, are in `results/E1_template_svm_augmented/`.

Draw any experiment's predictions on test boards (TP green, FP red, missed yellow):
`uv run python -m dataset.explore --pred <EXP>`
