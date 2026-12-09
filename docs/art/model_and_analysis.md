# Report Notes: E2 — RT-DETR Model Understanding & Analysis (Art)

> Complementary to `docs/person1_notes.md` (Chat: Dataset, Image Processing, E0 Baseline) and `docs/art_literature.md` (Art: 2 IEEE Xplore papers — Zhao et al., CVPR 2024; Li & Guo, IEEE ICICML 2025).
> Quantitative rows are synced from `results/E2_rtdetr/metrics.json`, `results/E2_rtdetr_150ep/metrics.json`, and `results/comparison.csv` (Kaggle `E2_rtdetr_1024` remains a failed 50-epoch ablation).

---

## Criterion 4: Model Understanding — RT-DETR (`rtdetr-l`)

### 1. Why RT-DETR (CNN + Transformer) alongside YOLO11n (CNN)?
- **Baseline (`E0` / `E0_full50`):** `YOLO11n` is a purely convolutional one-stage detector that predicts dense candidate boxes across a feature grid and relies on **Non-Maximum Suppression (NMS)** to filter duplicates.
- **Our Method (`E2`):** **RT-DETR (Real-Time DEtection TRansformer)** (`rtdetr-l` in Ultralytics) is a **hybrid CNN-Transformer end-to-end detector** that removes NMS completely via **Hungarian bipartite matching** during training and combines **global self-attention** with multi-scale CNN fusion.
- **Research question for PCB inspection:** On unseen bare PCB boards (`board-disjoint` split: 420 train / 120 val / 153 test images, tiny defects ~2–3% of image width), does global self-attention + NMS-free set prediction improve recall/precision on fine copper-track anomalies compared to a lightweight CNN baseline, and at what speed/compute trade-off?

### 2. Architecture Breakdown (Input RGB Board → End-to-End Boxes)

```text
Input PCB Image (640×640 or 1024×1024)
   │
   ▼
1. CNN Backbone (HGNetv2)
   └─ Extracts multi-scale feature maps: S3 (stride 8, fine detail), S4 (stride 16), S5 (stride 32, semantic)
   │
   ▼
2. Efficient Hybrid Encoder  [Key speed innovation over vanilla DETR]
   ├─ AIFI (Attention-based Intra-scale Feature Interaction):
   │     Runs Transformer self-attention ONLY on S5 (lowest spatial resolution, highest semantics)
   │     → avoids O(N²) attention cost on high-resolution S3/S4 maps while capturing global board context.
   └─ CCFF (CNN-based Cross-scale Feature Fusion):
         Fuses the attention-refined S5 back with S4 and S3 using lightweight RepBlock CNN pathways
         → recovers fine spatial localization needed for tiny 49–78 px PCB defects.
   │
   ▼
3. Uncertainty-Minimal Query Selection + Transformer Decoder (6 layers)  [Key accuracy innovation]
   ├─ Selects top-300 encoder features with minimal discrepancy between classification confidence and IoU localization.
   └─ Decoder layers iteratively refine the 300 object queries via cross-attention and output
      (class, cx, cy, w, h, confidence) directly — NO NMS post-processing required.
```

### 3. Training & Loss Formulation
- **Set-based Hungarian Matching:** Pairs each ground-truth defect with exactly one predicted query (one-to-one assignment), eliminating duplicate boxes at the architectural level.
- **Loss terms:** Classification loss (**Varifocal Loss / VFL**, aligning class score with localization IoU) + Box regression (**L1 + GIoU loss**) + **Auxiliary denoising queries** (stabilizes convergence on small datasets).
- **PCB-specific Training Recipe (`src/dataset/rtdetr.py`, `docs/art_rtdetr_recipe.md`):**
  - **Optimizer & LR:** `AdamW`, `lr0=1e-4`, `warmup_epochs=3` (Transformers diverge under YOLO's high SGD learning rates).
  - **Precision:** `amp=False` (FP32) to prevent attention/matcher NaN instability on small batches.
  - **Augmentation:** Reuses team's `dataset.preprocess.AUGMENT` with `mosaic=0.0` (4-image mosaic fragments tiny PCB defects and destabilizes Hungarian matching).
  - **No premature early stopping:** `patience=0`, full `50` epochs (matching `E0_full50` because val has only 2 boards and noisy epoch-to-epoch mAP).
  - **Resolution ablation (`640 px` vs `1024 px`):** At `640 px`, a 60 px defect on a 3000 px board shrinks to ~13 px; testing `1024 px` directly tests whether higher input resolution relieves the tiny-object bottleneck.

---

## Criterion 5: Quantitative Comparison (Board-Disjoint Test Set: Boards 05, 06, 10)

All models are evaluated through the exact same contract (`src/dataset/evaluate.py` on 153 test images / 728 boxes):

| Experiment | Model / Family | Input Size | Epochs | P | R | F1 | mAP50 | mAP75 | mAP50-95 | FPS | Platform / Hardware |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **E0** | YOLO11n (repo recipe, early stop ep 22) | 640 | 22 | 0.373 | 0.209 | 0.257 | 0.196 | 0.025 | 0.063 | 14.0 | Apple M2 (MPS/CPU) |
| **E0_full50** | YOLO11n (same recipe, `patience=0`) | 640 | 50 | 0.465 | 0.335 | 0.353 | 0.296 | 0.034 | 0.104 | 11.9 | Apple M2 (MPS/CPU) |
| **E2_rtdetr** | RT-DETR-L (`AdamW`, `AUGMENT`, FP32, `batch=8`, `lr0=1e-4`) | 640 | 50 | 0.199 | 0.308 | 0.058 | 0.067 | 0.016 | 0.027 | 9.73 | Google Colab Pro (T4, ~81 min) |
| **E2_rtdetr_150ep** | RT-DETR-L (`AdamW`, `AUGMENT`, FP32, `batch=8`, `lr0=2e-4`) | 640 | 150 | 0.202 | 0.351 | 0.064 | 0.068 | 0.007 | 0.022 | 9.81 | Google Colab Pro (T4, **4.73 h** train) |
| **E2_rtdetr_1024** | RT-DETR-L (`AdamW`, `AUGMENT`, FP32, `batch=4`) | 1024 | 50 | 0.000 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 | 5.75 | Kaggle GPU (T4 x2, ~181 min) |

*(Reference-only leaked weights from the reference repo: `E0_repo_640` mAP50=0.435, `E0_repo_1280` mAP50=0.680 — trained on 3 datasets including our test boards, so not directly comparable.)*

### Per-Class Breakdown (`E2_rtdetr` 50 ep vs `E2_rtdetr_150ep` 640 px)
| Class | `E2_rtdetr` AP50 / R | `E2_rtdetr_150ep` AP50 / R |
|---|---|---|
| **`missing_hole`** | 0.273 / **0.861** | **0.283** / **0.934** |
| **`mouse_bite`** | 0.035 / 0.310 | **0.059** / **0.442** |
| **`open_circuit`** | 0.023 / 0.304 | 0.030 / 0.384 |
| **`short`** | **0.054** / 0.373 | 0.022 / 0.345 |
| **`spur`** | 0.012 / 0.000 | 0.011 / 0.000 |
| **`spurious_copper`** | 0.004 / 0.000 | 0.005 / 0.000 |

---

## Criterion 6: Analysis, Limitations & Q&A Prep

### 1. Key Experimental Findings
1. **150-epoch extension (`E2_rtdetr_150ep`, `mAP50=0.068`) vs 50-epoch (`E2_rtdetr`, `mAP50=0.067`):** Tripling the schedule (+`lr0=2e-4`) lifted **recall** (0.351 vs 0.308) and per-class AP on several classes (`missing_hole`, `mouse_bite`) but overall test mAP50 barely moved — still far below `E0_full50` (0.296), confirming the bottleneck is data diversity (5 boards) + query over-prediction, not epoch budget alone.
2. **Why YOLO11n (`E0_full50`, `mAP50=0.296`) outperforms RT-DETR-L (`E2_rtdetr_150ep`, `mAP50=0.068`) on 420 board-disjoint images:**
   - **Inductive bias & parameter efficiency:** `YOLO11n` (~2.6M params) has strong CNN translation-equivariance that generalizes well from only **5 unique training boards (420 images)**. `RT-DETR-L` (~32M params) relies on global self-attention + 300 Hungarian-matched queries, which require far more training diversity and longer schedules (100–200+ epochs) to converge.
   - **Query over-prediction:** Because `rtdetr.py` evaluates at `conf=0.001` (matching `evaluate.py`), RT-DETR emitted `45,900` raw boxes across 153 images (300 queries/image), causing high background false positives on `missing_hole` (`782` background FP vs `103` TP) despite achieving **86.1% Recall** on `missing_hole`.
3. **Why `E2_rtdetr_1024` collapsed (`mAP50=0.000`):**
   - Increasing input resolution to `1024×1024` forced `batch=4` (to fit 15 GB VRAM in FP32) and increased spatial encoder tokens by `2.56×`. With only 50 epochs and `lr0=1e-4`, Hungarian matching never stabilized on the 5 training boards.
4. **Gap vs Published Literature (Li & Guo, ICICML 2025 on PKU-PCB):**
   - Published papers typically report >90% mAP50 on PKU-PCB using **random image-level splits** (same 10 boards in train & test) and 100–300 epochs. Our **board-disjoint split** enforces true unseen-board generalization.

### 2. Known Limitations & Failure Modes
1. **Small training diversity (only 5 unique training boards):** Vision Transformers have weaker inductive bias than CNNs and can overfit to training board layouts when only 5 bare boards exist.
2. **Tiny-defect downsampling:** Even at 1024 px, ~2–3% width defects span only ~20–30 px; sliding-window tiling (SAHI) or frequency-aware fusion (as in Li & Guo, 2025) would be the next step.
3. **Compute & latency:** `rtdetr-l` has substantially higher FLOPs/VRAM than `yolo11n`, making it less suitable for CPU-only edge deployment without distillation/pruning.

### 3. Cloud GPU Workflow Comparison (Internal Note for Capstone)
| Dimension | Google Colab Pro (via Dia browser) | Kaggle GPU (Headless `kaggle` CLI) |
|---|---|---|
| Experiment run | `E2_rtdetr` (640 px) | `E2_rtdetr_1024` (1024 px) |
| Setup friction | Interactive notebook, requires browser + click | 1-time `~/.kaggle/access_token`, then pure CLI `push`/`status`/`output` |
| Runtime / stability | *TBD after run* | *TBD after run* |
| Best use in Capstone | Quick prototyping & visual debugging | Reproducible long training sweeps / ablations |
