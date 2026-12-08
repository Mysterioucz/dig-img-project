# E2_frcnn: Faster R-CNN — presentation notes

Everything here is measured on **our test split** (boards 05, 06, 10: 153 images, 728 defects, never seen in
training) with the shared evaluator (`python -m dataset.evaluate`). Sources: `results/E2_frcnn/metrics.json`,
`results/E2_frcnn/train_log.csv`, `results/comparison.csv`.

**One-line result:** Faster R-CNN reaches **mAP50 0.857** vs **0.296** for the baseline (E0_full50), finds
**95 % of the defects** at confidence 0.25 (baseline: 19 %), but runs **~3x slower** and produces many
false alarms unless the confidence threshold is set high.

---

## 1. What I did (Criterion 5: my experiment)

| | **Baseline E0_full50** (chat) | **E2_frcnn** (mine) |
|---|---|---|
| Detector family | One-stage CNN (YOLO11n) | **Two-stage CNN** (Faster R-CNN) |
| Backbone | YOLO11n, ~2.6 M params | ResNet-50 + FPN, **43.3 M params** |
| Pretrained on | COCO | COCO |
| Input size | long side 640 px | short side 800 px (≈ 800 × 1200) |
| Median defect size the model sees | **~16 px** | **~23 px** (65 px in the original photo) |
| Anchors | anchor-free | 16–256 px (torchvision default 32–512, made smaller for tiny defects) |
| Frozen layers | first 10 frozen | none (whole network fine-tuned) |
| Augmentation | repo recipe: strong (hue 0.5, rotate ±180°, shear 30°) | flips, 90° rotations, mild HSV (`dataset.preprocess.AUGMENT` values) |
| Optimiser / schedule | Ultralytics default, 50 epochs | SGD lr 0.005, warm-up + cosine, 30 epochs, AMP |
| Batch | auto | 2 images (3.5 GB of an 8 GB RTX 5060) |
| Training time | not recorded (the early-stopped E0 took ~9 min on an Apple M2) | 51 min (RTX 5060 laptop) |
| Model selection | best val mAP | best val mAP50-95 → epoch 24 |

Same for both: board-disjoint split, seed 42, same test boards, same evaluator and metrics.

Run it: `python -m dataset.frcnn --train` (train + evaluate) or
`python -m dataset.frcnn --weights weights/E2_frcnn_best.pt` (evaluate only).

---

## 2. Model understanding (Criterion 4): pipeline, how it works, why

### Pipeline

```mermaid
flowchart LR
    A[PCB photo<br/>~3000x2000] --> B[Resize<br/>short side 800]
    B --> C[ResNet-50<br/>backbone]
    C --> D[FPN<br/>5 feature maps<br/>P2..P6]
    D --> E[Stage 1: RPN<br/>anchors 16-256 px<br/>object vs background]
    E --> F[~1000 proposals<br/>after NMS]
    F --> G[RoIAlign<br/>7x7 patch per proposal<br/>from matching FPN level]
    D --> G
    G --> H[Stage 2: box head<br/>class + refined box]
    H --> I[NMS per class<br/>boxes + scores]
```

### How each step works (say it like this)

1. **Resize.** The photo is shrunk so the short side is 800 px. A 65 px defect becomes ~23 px.
2. **Backbone (ResNet-50).** A deep CNN turns the image into feature maps. Early layers see edges and
   copper texture; deep layers see "what" something is but at low resolution.
3. **FPN (Feature Pyramid Network).** Takes the deep, meaningful features and passes them **back down**
   (top-down + lateral connections) so every resolution level knows *what* things are. The finest level
   (P2, 1/4 of the image size) keeps tiny defects visible. **This is what makes small defects findable.**
4. **Stage 1 — Region Proposal Network (RPN).** At every location of every FPN level it places anchor
   boxes (3 shapes) and asks two things: *is there an object here?* and *how should the box move to fit
   it?* Keeps the ~1000 best candidates. Most of the clean board is thrown away here.
5. **RoIAlign.** Cuts a fixed 7×7 feature patch for each candidate, from the FPN level that matches its size.
6. **Stage 2 — detection head.** Looks at each candidate *again* and decides the class (6 defects or
   background) and refines the box.
7. **NMS.** Removes duplicate boxes on the same defect.

### One-stage (YOLO baseline) vs two-stage (mine)

| | YOLO (one-stage) | Faster R-CNN (two-stage) |
|---|---|---|
| How it detects | predicts class + box at every grid cell in **one pass** | **first** finds candidate regions, **then** classifies each one |
| Analogy | glance at the whole board once | glance to find suspicious spots, then zoom in on each |
| Strength | fast, small | accurate, good with lots of background and small objects |
| Weakness | small objects get few pixels and one chance | slower, bigger, more settings (anchors, NMS) |

### Why this model for PCB defects

- Each defect covers **< 0.1 %** of the board area (median 65 × 65 px in a ~3000 × 2000 photo). A two-stage detector separates "where is something" (RPN)
  from "what is it" (head), which suits a huge background with a few tiny objects.
- FPN gives a **high-resolution feature level**, built for small objects (paper 2).
- It is the classic, well-studied alternative to YOLO, so the comparison means something:
  one-stage (baseline) vs two-stage (mine) vs transformer (RT-DETR, art).

---

## 3. Results (Criterion 5)

### Overall, test split

| Experiment | P | R | F1 | mAP50 | mAP75 | mAP50-95 | FPS |
|---|---|---|---|---|---|---|---|
| E0 (baseline, early-stopped) | 0.373 | 0.209 | 0.257 | 0.196 | 0.025 | 0.063 | 14.0 (M2 CPU) |
| E0_full50 (baseline, 50 epochs) | 0.465 | 0.335 | 0.353 | 0.296 | 0.034 | 0.104 | 11.9 (M2 CPU), 15.3 (RTX 5060) |
| **E2_frcnn (mine)** | **0.770** | **0.904** | **0.817** | **0.857** | **0.311** | **0.423** | 4.7 (RTX 5060) |
| E0_repo_1280 (released weights, *saw the test boards*) | 0.825 | 0.567 | 0.658 | 0.680 | 0.141 | 0.279 | 5.2 (M2 CPU) |

P/R/F1 are at the confidence threshold that maximises F1 (Ultralytics' rule, used for every row).

### Per class (mAP50)

| Class | E0_full50 | **E2_frcnn** | E2_frcnn P | E2_frcnn R |
|---|---|---|---|---|
| mouse_bite | 0.303 | **0.976** | 0.968 | 0.952 |
| short | 0.345 | **0.904** | 0.958 | 0.831 |
| spur | 0.236 | **0.887** | 0.933 | 0.871 |
| spurious_copper | 0.224 | **0.877** | 0.529 | 0.924 |
| open_circuit | 0.218 | **0.803** | 0.564 | 0.855 |
| missing_hole | 0.449 | **0.694** | 0.665 | 0.992 |

### Training curve (`results/E2_frcnn/train_log.csv`)

Val mAP50 0.15 → 0.70 → 0.85 → 0.90 in the first 4 epochs, then flat around 0.93–0.95 from epoch ~10.
Best val mAP50-95 0.451 at epoch 24. Test mAP50-95 0.423 is close to val, so it is **not overfitting
to the val boards**.

Figures for slides: `results/E2_frcnn/predictions.png`, `confusion_matrix_normalized.png`,
`PR_curve.png`, `F1_curve.png`, `results/comparison.png`.

---

## 4. Interpreting the results (Criterion 6)

### 4.1 It finds almost everything: recall

At confidence ≥ 0.25: **694 of 728 defects found (95 %)**, only 34 missed. The baseline finds 138
(19 %). Missing defects was the baseline's main failure (chat's notes), and this model largely fixes it.

### 4.2 The catch: false alarms and the threshold

| Confidence threshold | Found (TP) | False alarms (FP) | Missed | Precision | Recall | FP per image |
|---|---|---|---|---|---|---|
| 0.25 (usual default) | 694 | 1,241 | 34 | 0.36 | 0.95 | 8.1 |
| 0.50 | 690 | 973 | 38 | 0.42 | 0.95 | 6.4 |
| **0.965 (F1 peak)** | 649 | 201 | 79 | **0.76** | **0.89** | **1.3** |

- The table's P = 0.77 / R = 0.90 is at **0.965**, not 0.25. To use this model you must set a
  **high threshold**. That is normal for Faster R-CNN: its scores for true defects are close to 1.0.
- False alarms come mostly from two classes: **open_circuit (502)** and **spurious_copper (490)** of
  the 1,241 at 0.25. Normal board features look like them: a gap between two tracks looks like an
  open circuit, an extra copper pad looks like spurious copper. See the red box in
  `predictions.png` (05_short_01): an "open_circuit" on a correct track.
- **It almost never confuses defect types** (only 7 class mix-ups in the confusion matrix). Errors are
  "defect vs no defect", not "which defect".
- **Show this with the confusion matrix** `docs/frcnn/figures/confusion_matrix.png` (0.25 vs 0.965 side
  by side). Read it as: the bottom row ("background" predicted as a defect) is the **false alarms**, the
  right column (a real defect predicted as background) is the **misses**, and the 6×6 off-diagonal block is
  wrong type (7 at 0.25, 3 at 0.965). Raising the threshold empties most of the bottom row
  (1,238 → 198) and only grows the right column a little (31 → 76).
  Its counts differ by about 3 from the table above because the confusion matrix (Ultralytics, same as
  chat's evaluator) matches boxes ignoring class first; the table matches same-class only.

### 4.3 Boxes are found but loose: mAP50 vs mAP75

mAP50 0.857 but mAP75 0.311. The model puts a box on the defect, but often not tight enough to overlap
75 %. On a ~23 px object, a 3–4 px offset is enough to drop below 0.75 IoU. The baseline has the same
pattern (0.296 → 0.034). Worst: **short** (mAP75 0.143): it is found well (mAP50 0.904) but its boxes are
the least tight of all classes.

### 4.4 Why missing_hole is the "worst" class

Recall 0.99 (finds every hole) but precision 0.67: it also flags real, correct drill holes. Its
mAP50 (0.694) is lower than the others even though it was the baseline's easiest class.

### 4.5 Why it beats the baseline so much (be honest: several changes, not just the architecture)

1. **More pixels per defect:** ~23 px vs ~16 px. Chat showed the same effect on the released YOLO:
   imgsz 640 → 1280 raised mAP50 0.435 → 0.680.
2. **FPN + small anchors** are designed for small objects.
3. **Whole network trained** (baseline freezes 10 layers) and **milder augmentation** (the repo's hue
   0.5 turns boards purple).
4. **Bigger model:** 43 M vs ~2.6 M parameters.

So the comparison is "**baseline recipe vs a recipe tuned for tiny defects with a two-stage detector**".
A fully controlled architecture-only comparison would need the same input size and augmentation for
both (possible follow-up).

### 4.6 Speed

4.7 FPS end-to-end on an RTX 5060 laptop GPU: **~82 ms reading + resizing the 3000 px JPEG** and
**~88 ms in the model** (model alone ≈ 11 FPS). The YOLO baseline runs at 15.3 FPS on the same GPU.
Two stages, a 17x larger network and bigger input images explain the gap.

---

## 5. Advantages and disadvantages (Criterion 6)

**Advantages**
- Highest accuracy of our experiments: mAP50 0.857, mAP50-95 0.423 (4x the baseline).
- Very high recall (95 % at 0.25): good for inspection, where missing a defect is worse than a false alarm
  that a human re-checks.
- Almost no confusion between defect types.
- Generalises to unseen boards (test ≈ val).
- Standard, well-understood model; COCO-pretrained in torchvision; trains in under an hour on a laptop GPU.

**Disadvantages / limitations**
- ~3x slower than YOLO (4.7 vs 15.3 FPS); fine for offline inspection, borderline for a fast line.
- Many false alarms unless the threshold is very high (0.96); open_circuit and spurious_copper are the
  worst.
- Loose boxes (mAP75 0.31).
- Bigger model (43 M params, 167 MB weights) and more settings (anchors, NMS, input size).
- Not a controlled comparison: input size, augmentation, freezing and model size all differ from the
  baseline.
- Single training run (seed 42), only 3 test boards, synthetic defects: numbers have noise and real
  production boards will be harder.

---

## 6. Literature review (Criterion 2): my 2 papers

Full text in `docs/frcnn/literature.md`. Short version for slides:

| Paper | What it does | Strengths | Limitations |
|---|---|---|---|
| **Ren, He, Girshick, Sun. "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks." NeurIPS 2015.** arXiv:1506.01497 | Two-stage detector. A **Region Proposal Network** shares the backbone features with the detector and proposes regions using anchors; a second stage classifies and refines each region. | Proposals become almost free; end-to-end trainable; state of the art on PASCAL VOC 2007/2012 and COCO with only 300 proposals per image; basis of several 1st-place ILSVRC & COCO 2015 entries. | 5 FPS with VGG-16 (slower than one-stage detectors); a single feature map, so weak on small objects; anchors and NMS to tune. |
| **Lin, Dollár, Girshick, He, Hariharan, Belongie. "Feature Pyramid Networks for Object Detection." CVPR 2017.** arXiv:1612.03144 | Builds a **multi-scale feature pyramid** inside the CNN with a top-down pathway and lateral connections, so every level has strong features; objects are detected on the level that fits their size. | Big gain on small objects at little cost: in Faster R-CNN (ResNet-50, COCO minival) AP 31.6 → 33.9 and **small-object AP 13.2 → 17.8** (Table 3); state-of-the-art single-model COCO results "without bells and whistles". | Extra memory and computation; tiny objects still need enough input resolution. |

**How they connect to my model:** my detector *is* Faster R-CNN (paper 1) with an FPN backbone (paper 2).
Paper 1 gives the two-stage design; paper 2 gives the small-object ability that PCB defects need.
Our results reflect both: very high recall on tiny defects (FPN) and the speed cost of two stages.

### 6.1 How we use each paper (figures taken from the papers)

Paper figures cropped from the arXiv PDFs: `docs/frcnn/figures/paper/` (cite them on the slide as written
under each one). Three slides pair a paper figure with the same idea in our model:

| Figure | Paper part | What it shows about our model |
|---|---|---|
| `paper_pipeline_map.png` | Ren Fig. 2 + Fig. 3, Lin Fig. 3 | Each stage of our pipeline and the paper it comes from; what we kept vs changed |
| `paper_vs_ours_anchors.png` | Ren Fig. 3 (RPN, k = 9 anchors) | Paper's anchors 128–512 px vs our defects (median 23 px) → we use 16–256 px |
| `paper_vs_ours_fpn.png` | Lin Fig. 3 + Eq. (1) | Our real P2–P6 feature maps; Eq. 1 sends every defect (all 1,624) to P2 |

Facts checked in the PDFs (quote these):

| | Faster R-CNN paper (Ren) | FPN paper (Lin) | Ours |
|---|---|---|---|
| Backbone | ZF / VGG-16, one feature map (stride 16) | ResNet-50/101 + pyramid P2–P6 | ResNet-50 + FPN (torchvision v2, COCO weights) |
| Anchors | 3 sizes 128², 256², 512² × 3 ratios = 9 per position (Sec. 3.3) | one size per level: 32²…512² on P2…P6 × 3 ratios (Sec. 4.1) | 16²…256² on P2…P6 × 3 ratios |
| Input size | short side s = 600 | short side 800 | short side 800, long side ≤ 1333 |
| RoI features | RoI pooling | RoI pooling 7×7 + two 1024-d fc; level by Eq. 1, k0 = 4 | RoIAlign 7×7, level by Eq. 1, k0 = 4 |
| Proposals at test | 300 | – | 1000 (torchvision default) |

Talking point: "From paper 1 we took the two-stage idea and the anchor-based RPN; from paper 2 the pyramid,
and its Eq. 1 tells us every PCB defect is processed on P2, the 4-pixel-stride level. The only thing we had to
change was the anchor size, because the papers were designed for COCO objects 5–20× bigger than our defects."

---

## 7. Suggested slides (5–6 slides)

1. **Model and why**: two-stage detector + FPN, one sentence each; "glance, then zoom in" analogy.
2. **Pipeline diagram**: `paper_pipeline_map.png` (where each stage comes from), then
   `paper_vs_ours_anchors.png` and `paper_vs_ours_fpn.png` for the literature link.
3. **Setup vs baseline** (section 1 table, trimmed to 6 rows).
4. **Results**: overall table + `comparison.png`; headline "mAP50 0.30 → 0.86, recall 19 % → 95 %".
5. **What it gets wrong**: `confusion_matrix.png` + `predictions.png` + mAP50 vs mAP75.
6. **Trade-offs**: advantages / disadvantages, speed 4.7 vs 15.3 FPS.

## 8. Likely Q&A

- **Why is it so much better than YOLO?** Mainly more pixels per defect, FPN + small anchors, full
  fine-tuning and a bigger network (4.5). Not only "two-stage is better".
- **Isn't P = 0.77 misleading if the default threshold gives 0.36?** It is the max-F1 threshold, the same
  rule used for every experiment and the reference repo. For deployment we would pick a threshold:
  ~0.96 gives 1.3 false alarms per image and still finds 89 % of defects.
- **Did you tune on the test set?** No. Model selection used val boards only (08, 11); test boards
  (05, 06, 10) were used once at the end.
- **Is it overfitting?** Test mAP50-95 0.423 vs val 0.451: close.
- **Is there a leak? The result is suspiciously good.** Checked three ways (2026-12-08):
  1. *Data:* train / val / test share no board and no file. Every test image differs from its closest
     train image by RMS ≥ 9.9 on a 32×24 grey thumbnail; images of the same board differ by only 0.2.
  2. *Code:* training reads only `train/` and `val/`; the test step reads only test **images**, never
     their labels; starting weights are torchvision's COCO weights (everyday photos, no PCBs).
  3. *Shuffle test:* scoring the predictions against the wrong image drops mAP50 from 0.857 to
     **0.003** (same board, same defect type, other image) and **0.000** (random image). The
     predictions depend on the actual defects in each picture.
- **Shouldn't the baseline be the best?** No: the baseline is the *reference point*, the repo's recipe
  re-run on our split. It is deliberately the starting recipe (nano model, 640 px, 10 frozen layers,
  strong colour augmentation), and chat's notes already show it is under-trained. The experiments exist to
  beat it.
- **Why is it slow?** Two stages, 43 M parameters, larger input. Half the time is reading the 3000 px JPEG.
- **Why change the anchors?** Defects are ~23 px after resizing; torchvision's smallest anchor is 32 px.
  16–256 px anchors match the defect sizes, and the pretrained weights still load because the number
  of anchors per location is unchanged.
- **What would you do next?** Same input size for all models (fair comparison), a 1024 px run, and
  using the defect-free template to suppress false alarms on normal board features.
