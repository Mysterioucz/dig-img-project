# Report notes: Dataset, image processing, baseline (Person 1)

Numbers come from `results/dataset/stats.json` and `results/comparison.csv`. Re-check them if the data is regenerated.

## Criterion 1: Dataset

**Source.** Kaggle "PCB Defects" (akhatova/pcb-defects), which is the PCB_DATASET from Huang & Wei (2019), Peking University Open Lab.
Images are high-resolution photos (about 2240–3056 × 1586–2530 px) of **10 bare boards**. Defects were added synthetically, and each
image holds 1–6 defects (mostly 3 or 5) of a **single** type. Annotations are Pascal VOC XML, which we converted to YOLO txt. The dataset also ships a defect-free
template of each board (`PCB_USED/`), which the classical method E1 needs. The `rotation/` folder (rotated copies) is not in the split. It is only used to demo alignment (Criterion 3).

| | |
|---|---|
| Images | 693 (115–116 per class) |
| Boxes | 2,953 (482–503 per class), balanced |
| Classes | missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper |
| Defect size | median box side 49–78 px, about 2–3 % of image width (`box_sizes.png`). These are tiny objects. |

**Split.** Board-disjoint, seed 42 (`data/splits.json`). Every image of a board goes to the same split, so the test set holds
**boards the models never saw in training**. A random image-level split would put almost the same board (with a different
synthetic defect) in both train and test, and that would inflate the scores.

| split | boards | images | boxes |
|---|---|---|---|
| train | 01 04 07 09 12 | 420 (61 %) | 1,624 |
| val | 08 11 | 120 (17 %) | 601 |
| test | 05 06 10 | 153 (22 %) | 728 |

The proportions are not exactly 70/15/15 because a split can only grow one whole board at a time (60 or 120 images per board). Each split holds all 6 classes
in near-equal numbers (`class_distribution.png`).

**Figures:** `results/dataset/class_distribution.png`, `box_sizes.png`, `samples.png` (one labelled board per class, plus a zoom on the defect),
`template_pairs.png` (template vs defective board vs |difference|. The templates are already pixel-aligned with the images, mean |diff| about 1.3 grey levels,
so the difference image isolates the defect).
**Output visualisation:** `results/<EXP>/predictions.png` (made by `python -m dataset.explore --pred <EXP>`) draws the model output on test boards.
**Input/output definition:** the input is an RGB board image. The output is a list of boxes `(class, cx, cy, w, h, confidence)`.

## Criterion 2: dataset papers (citations checked 2026-12-06)

1. **Huang & Wei (2019): PCB_DATASET [1]**
   *What it does:* publishes 1,386 synthetic-defect images of 10 bare boards with 6 defect types (693 originals, plus rotated copies
   for registration), released together with the defect-free templates. It proposes a **reference-based** method: compare the image with the template
   to locate candidate defects, then classify each one with a CNN. It does not classify pixel by pixel.
   *Strengths:* a public, labelled, class-balanced benchmark with templates and rotated images, so registration methods can be tested too.
   *Limitations:* the defects are synthetic and there are only 10 boards, so they may not look like real defects. Each image holds a single defect type. A random
   image-level split leaks boards into the test set, which is why we split by board.
2. **Lv, Ouyang et al. (2024): DsPCBSD+ [2]**
   *What it does:* 10,259 images of **real** defects from a PCB manufacturer (Guangzhou FastPrint), with 20,276 boxes across 9 classes, in YOLO and COCO
   format. It benchmarks Co-DETR and YOLOv6-L6 with 5-fold cross-validation. The reference repo's model uses its class names.
   *Strengths:* real industrial defects, about 15× more images than PCB_DATASET, and more classes (scratches and foreign objects).
   *Limitations (stated by the authors):* 2D images only, no solder-mask images, and the images are cropped. There are also no templates, so
   a classical reference-comparison method can't be run on it. Its class definitions differ from PCB_DATASET's, so the labels need mapping.

**References**

[1] W. Huang and P. Wei, "A PCB Dataset for Defects Detection and Classification," arXiv:1901.08204, 2019. https://arxiv.org/abs/1901.08204
[2] S. Lv, B. Ouyang, et al., "A dataset for deep learning based detection of printed circuit board surface defect," *Scientific Data*, vol. 11, 2024.
    doi:10.1038/s41597-024-03656-8 (**TODO:** add the article number and full author list from the publisher page, which needs a browser)

## Criterion 3: image processing: `src/dataset/preprocess.py`, figures in `results/preprocess/`

| # | Method | Why it's needed | Before → after (from the figures) |
|---|---|---|---|
| 1 | **Alignment**: ORB keypoints + RANSAC homography | E1 subtracts a template, which only works if the board lines up pixel for pixel | rotated board from the dataset's `rotation/` folder: mean \|img − template\| 47.6 → **6.1** (1,917 inliers) |
| 2 | **CLAHE** on the LAB L channel | evens out lighting and contrast without shifting colours | L-channel std 29.1 → 42.1, and on a dimmed copy 16.3 → 29.9 |
| 3 | **Noise addition**: Gaussian σ=15 and salt & pepper 2 % | simulates sensor noise and dust or dead pixels for the E3 robustness test | PSNR 25.6 dB / 21.0 dB |
| 4 | **Denoising**: median 3×3 and bilateral | removes noise before alignment and detection | Gaussian: median 31.3, **bilateral 32.7** dB. Salt & pepper: **median 38.1**, bilateral 21.0 dB. So each noise type needs its own filter. |
| 5 | **Augmentation** (`AUGMENT`, for E2) | gives the model more variety in training | flips, ±10° rotation, brightness ±30 %, small hue shift. The repo's hsv_h=0.5 is shown as too strong (it turns the board purple or red). |

`0_pipeline.png` is the step-by-step diagram with an image under each step: noisy, rotated input → denoise → align → CLAHE → E1 preview (|diff|, threshold, opening).
The preview finds the real defects but also some false spots near the board corner (leftover alignment and lighting differences). This is a known E1 failure mode to discuss.

## Criterion 5: E0 baseline, the reference repo's recipe re-run on our split

**Why we re-run it instead of using the repo's released model or its reported numbers.**
The reference repo split PCB_DATASET with `random.Random(42)` (70/15/15), but it shuffled a file list built with
`Path.iterdir()`, and that order depends on the filesystem of the machine that ran it. Even with the same seed we cannot rebuild its
train/test lists. Its split is also image-level, so every one of the 10 boards (our test boards 05, 06 and 10 included) was in its
training data. The released weights, and the scores the repo reports, therefore cannot be compared fairly with our methods.

So **E0 = the repo's stage-1 training recipe** (`modelling_copper_track.ipynb`: YOLO11n from COCO weights, imgsz 640, freeze 10,
50 epochs, patience 5, the same augmentation), **re-trained only on our board-disjoint train split with seed 42** (`python -m dataset.baseline --train`).
Two settings were dropped, and neither changes the results: `auto_augment=0.0` (the current Ultralytics rejects it, and it only affects classification models) and `cache="disk"` (only for speed, and it writes about 9 GB).

| run | P | R | F1 | mAP50 | mAP75 | mAP50-95 | FPS (CPU, Apple M2) |
|---|---|---|---|---|---|---|---|
| **E0** (repo recipe, our split, seed 42) | 0.373 | 0.209 | 0.257 | 0.196 | 0.025 | 0.063 | 14.0 |
| E0_full50 (same recipe, early stopping off) | 0.465 | 0.335 | 0.353 | 0.296 | 0.034 | 0.104 | 11.9 |
| E0_repo_640 (released weights, leaked) | 0.648 | 0.407 | 0.497 | 0.435 | 0.097 | 0.180 | 13.7 |
| E0_repo_1280 (released weights, leaked) | 0.825 | 0.567 | 0.658 | 0.680 | 0.141 | 0.279 | 5.2 |

**E0 reading.** Training stopped early at epoch 22 (best epoch 17, patience 5; about 9 min on an Apple M2 with MPS). E0 is weak (mAP50 0.196).
Missing_hole is the easiest class (AP50 0.48) because a hole is a clear round shape, and open_circuit is the hardest (0.04).
The gap to the released weights (0.435 at the same imgsz 640) comes from 2 things: those weights were trained on far more data (3 datasets combined),
and they had already seen our test boards. This is why our own baseline is needed, and it leaves clear room for E2 to improve
(more epochs/patience, imgsz 1024 or tiling, `dataset.preprocess`).

**E0 vs E0_full50.** Turning early stopping off and running all 50 epochs raises mAP50 from 0.196 to 0.296, and val mAP50 was still rising at epoch 50
(0.38). So a large part of E0's weakness is **under-training**: patience 5 is too short when val holds only 2 boards and the score is noisy.
Every class except missing_hole improves (open_circuit goes from 0.04 to 0.22), and the missed defects (background row of the confusion matrix) drop
from 648 to 572 of 728. Even so, most defects are still missed. The other causes remain: the defects are tiny at imgsz 640, the backbone is frozen
(freeze 10), the augmentation is very strong (hsv_h 0.5), and there are only 420 train images.
`results/E0*/predictions.png` shows this visually (green = TP, red = FP, yellow = missed). Training curves are in `results/E0*/train_log.csv`.

The E0_repo rows are for reference only: they show an upper bound for a model that saw the test boards. With the released weights, going from
imgsz 640 to 1280 raises mAP50 from 0.435 to 0.680. At 640, a defect about 60 px across in the ~3000-px original shrinks to about 13 px.
This motivates Person 4's 640-vs-1024 / tiling experiment.
mAP75 is much lower than mAP50 (0.14 vs 0.68 at 1280), so the model finds defects but its boxes are loose. On tiny objects, a few pixels of
offset is enough to drop the IoU below 0.75.
The confusion matrix (`results/<EXP>/confusion_matrix_normalized.png`) shows almost no confusion between defect classes. The errors are mostly
missed defects (the background row), especially short and spurious_copper, plus false spurious_copper detections on clean copper.

## Criterion 6: limitations (Person 1's part)

- **No leakage in E0–E3.** Every model is trained only on train boards 01, 04, 07, 09 and 12. The repo's released weights leak the test boards, so they
  are reported only as E0_repo_*, never as the baseline.
- E0 copies the repo's recipe, not its data. The repo trained on 3 datasets combined (DsPCBSD+, MIXED PCB and PCB_DATASET) and then fine-tuned
  on large-image subsets. E0 sees only our 420 PCB_DATASET train images, so it is a weaker model than the released one, but it is a fair one.
- The test set has only 3 boards, so the scores are noisy. We report per-class support (`gt_boxes` in `metrics.json`).
- The defects are synthetic and every image holds a single defect type, so real production boards will be harder.
- P/R/F1 are reported at the max-F1 confidence threshold, so they are optimistic compared with a fixed threshold used in deployment.
