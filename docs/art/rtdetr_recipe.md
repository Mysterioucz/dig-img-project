# RT-DETR-L training recipe for PCB_DATASET

Use the existing raw board images and `data/pcb/data.yaml` with the frozen board-disjoint split and seed 42. The 420 images are the **training** split (boards 01/04/07/09/12). Select checkpoints on the 120 validation images (08/11) and score once on the 153 test images (05/06/10, 728 boxes across six classes). E0 scored **0.1958 mAP50** after stopping at epoch 22. E0_full50 scored **0.2957 mAP50** and is the primary 50-epoch reference. The released E0_repo checkpoints had seen the test boards. [Split and baseline notes](person1_notes.md) · [Comparison CSV](../results/comparison.csv)

## Two runs

| Run | Train and test size | Question |
|---|---:|---|
| `E3_rtdetr_640` | 640 | How does the RT-DETR recipe compare with the YOLO11n baselines at the same nominal size and 50-epoch budget? |
| `E3_rtdetr_1024` | 1024 | Does increasing train and test resolution together improve RT-DETR recall and localization? |

The YOLO11n comparison is between complete recipes. Model capacity, augmentation, freezing, optimization, and resize behavior differ. The RT-DETR pair varies only resolution. For boxes measuring 49–78 px along a ~3000 px board axis, the corresponding spans are roughly **10–17 px at 640**, **17–27 px at 1024**, and **21–33 px at 1280**. RT-DETR square-resizes, so the effective scale depends on the original axis length. At 1024 the input has 2.56× the pixels of 640. At 1280 it has 4×, with additional attention cost and memory pressure. Use 1024 as the high-resolution point on the 16 GB T4. [RT-DETR prediction preprocessing](https://docs.ultralytics.com/reference/models/rtdetr/predict/)

Run this from the repo root in a CUDA notebook with the project importable. Use the locked Ultralytics 8.4.228 and record PyTorch/CUDA versions, GPU, resolved training arguments and peak VRAM. Start each run from a fresh COCO-pretrained checkpoint.

```python
from ultralytics import RTDETR
from dataset.preprocess import AUGMENT

aug = dict(AUGMENT, mosaic=0.0, scale=0.10, degrees=5.0,
           translate=0.05, cutmix=0.0)
for size in (640, 1024):
    RTDETR("rtdetr-l.pt").train(
        data="data/pcb/data.yaml", device=0, seed=42, deterministic=False,
        imgsz=size, project="runs", name=f"E3_rtdetr_{size}",
        epochs=50, patience=0, batch=2, nbs=8,
        optimizer="AdamW", lr0=1e-4, weight_decay=1e-4,
        warmup_epochs=3.0, warmup_bias_lr=0.0, cos_lr=True, lrf=0.1,
        amp=False, freeze=0, multi_scale=0.0, **aug,
    )
```

AdamW at 1e-4 is a conservative starting point informed by the original RT-DETR config, which uses a separate lower backbone LR. This stock Ultralytics recipe uses one base LR. Three epochs of warmup give the new class head a gradual start. Disable early stopping for both runs so the two-board validation split cannot shorten either run. Use `best.pt` selected by validation fitness. Batch 2 is a starting estimate for FP32 on T4. Before committing to the pair, smoke-test full training steps and validation at 1024. If batch 2 runs out of memory, try batch 1 **for both runs**, keeping `nbs=8` as the nominal accumulation target. Record the actual batch and precision. [Original RT-DETR optimizer](https://github.com/lyuwenyu/RT-DETR/blob/main/rtdetr_pytorch/configs/rtdetr/include/optimizer.yml) · [Pinned Ultralytics trainer](https://github.com/ultralytics/ultralytics/blob/v8.4.228/ultralytics/engine/trainer.py)

## Augmentation and precision

- Keep the 0.5 horizontal and vertical flip probabilities and mild HSV jitter from `AUGMENT`. Use **mosaic off** to preserve board context and avoid seam artifacts or clipped defects. Use **scale 0.10** for mild size variation and **degrees 5** for small camera alignment changes. At 640, the original `scale=0.3` can shrink a ~10 px defect to ~7 px before clipping. Stronger rotations can blur fine traces and make the enclosing axis-aligned boxes looser. These are PCB-specific hypotheses. Hungarian matching still works with transformed labels, but weak visual evidence and loose or clipped boxes can make the class, L1 box and GIoU costs less informative. Inspect training-batch plots for legible defects and tight labels. Keep augmentation identical in both runs. [Project augmentation](../src/dataset/preprocess.py) · [Pinned Hungarian matcher](https://github.com/ultralytics/ultralytics/blob/v8.4.228/ultralytics/models/utils/ops.py)
- Use a Colab or Kaggle **CUDA GPU** for both runs. RT-DETR deformable attention uses `grid_sample`. MPS has had version-dependent operator coverage and CPU fallback for this path, so a successful forward pass alone cannot establish that the training stack is stable or fast. CUDA grid-sample backward is nondeterministic, so keep `deterministic=False` and log the seed. [Ultralytics RT-DETR guidance](https://docs.ultralytics.com/models/rtdetr/) · [PyTorch MPS issue](https://github.com/pytorch/pytorch/issues/97606) · [MPS fallback setting](https://docs.pytorch.org/docs/stable/mps_environment_variables.html)
- Start with **FP32**. Ultralytics warns that AMP can produce NaNs during bipartite matching. The pinned matcher casts class scores to FP32 and replaces non-finite costs, so also check that losses, gradients and validation metrics remain finite and meaningful. On T4, FP16 AMP (`amp=True`) is the reduced-memory option if FP32 is impractical. Smoke-test it at 1024, then use the same verified precision in both runs. A general AMP compatibility check cannot establish matcher stability. If NaNs, failed matching or skipped updates recur, restart in FP32 with a smaller shared batch or use a larger CUDA GPU. T4 lacks native BF16. On Ampere or later with native support, the pinned trainer accepts `amp="bf16"`, whose wider exponent range can reduce FP16 overflow. Validate it before using it for the pair. [RT-DETR trainer caveats](https://github.com/ultralytics/ultralytics/blob/v8.4.228/ultralytics/models/rtdetr/train.py) · [Pinned trainer precision handling](https://github.com/ultralytics/ultralytics/blob/v8.4.228/ultralytics/engine/trainer.py) · [NVIDIA precision support](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/introduction/introduction.html)

## Shared evaluation

Load each `best.pt` with `RTDETR` and predict each sorted test JPG at its assigned size, `conf=0.001`, `max_det=300`, batch 1 and `half=False`. Use the native RT-DETR predictor and retain confidence scores. Verify the class names against `dataset.prepare.CLASSES` and map by name. Export one file per image under `results/<EXP>/preds/` with the baseline format `class_id cx cy w h confidence`, using `boxes.xywhn` normalized to the **original** image. Time the same per-image prediction loop after warmup if reporting FPS. Existing E0 FPS is hardware-specific. [Baseline exporter](../src/dataset/baseline.py) · [RT-DETR predictor](https://github.com/ultralytics/ultralytics/blob/v8.4.228/ultralytics/models/rtdetr/predict.py)

```bash
for exp in E3_rtdetr_640 E3_rtdetr_1024; do
    uv run python -m dataset.evaluate "$exp"
    uv run python -m dataset.explore --pred "$exp"
done
uv run python -m dataset.evaluate --table
```

- Report mAP50, mAP75, mAP50–95, per-class AP50 and recall. Compare 640 with both E0 references and report the 1024-minus-640 change. Treat the change as a single-seed result on three held-out boards. [Shared evaluator](../src/dataset/evaluate.py)
- In `predictions.png`, check yellow misses on small opens and shorts, red false positives on clean copper or pads, duplicate boxes, and shifted or oversized boxes. Check suspect overlays against the original image and labels to rule out coordinate conversion errors. A gain at IoU 0.50 with little gain at 0.75 suggests localization still needs work. [Prediction plot code](../src/dataset/explore.py)
- In `confusion_matrix_normalized.png` (confidence >0.25, IoU >0.5), read rows as predicted classes and columns as true classes. Check the background row for misses, especially shorts and spurious copper, the background column for false detections, and off-diagonal cells for class swaps. Use raw counts and AP/PR curves alongside the normalized plot. If background misses rise at 0.25 while AP improves, check whether RT-DETR scores true detections below the plotting threshold. [Shared evaluator](../src/dataset/evaluate.py) · [Baseline error notes](person1_notes.md)
