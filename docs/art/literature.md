# Criterion 2: Prior Work — RT-DETR & Transformer-Based PCB Defect Detection (Art)

*Verified via IEEE Xplore (Chulalongkorn University MyAthens access) on 2026-12-07.*
*Complements Person 1's 2 dataset papers (Huang & Wei 2019; Lv et al. 2024) without overlap.*

---

## Paper 1: Zhao et al. (2024) — RT-DETR [1]

- **Citation:** Y. Zhao, W. Lv, S. Xu, J. Wei, G. Wang, Q. Dang, Y. Liu, and J. Chen, "DETRs Beat YOLOs on Real-time Object Detection," *2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 16–22 June 2024. `DOI: 10.1109/CVPR52733.2024.01605` (IEEE Xplore doc `10657220`).
- **What it does:** Introduces **RT-DETR (Real-Time DEtection TRansformer)**, the first real-time end-to-end Transformer object detector that removes Non-Maximum Suppression (NMS) while matching or beating YOLO models in speed and accuracy. It achieves this via two key designs:
  1. **Efficient Hybrid Encoder:** decouples intra-scale self-attention (AIFI, applied only to the highest-level feature map) from cross-scale CNN feature fusion (CCFF), cutting multi-scale encoder cost.
  2. **Uncertainty-Minimal Query Selection:** selects high-quality initial object queries for the Transformer decoder by minimizing the discrepancy between localization and classification distributions.
  3. **Flexible Speed Tuning:** allows adjusting the number of decoder layers at inference time without retraining.
- **Strengths:**
  - Eliminates NMS post-processing (and its threshold-tuning sensitivity), giving true end-to-end detection via Hungarian bipartite matching.
  - Achieves 53.1% / 54.3% AP on COCO at 108 / 74 FPS on a T4 GPU (RT-DETR-R50 / R101), outperforming comparable YOLOs and running ~21× faster than DINO-R50.
  - Global self-attention in the hybrid encoder captures long-range spatial context across the board.
- **Limitations:**
  - Heavier backbone and higher training VRAM/compute than nano CNN detectors like YOLO11n.
  - Self-attention is applied only to the lowest-resolution (deepest) feature map (S5), which can miss very tiny, low-contrast defects when input resolution is small (e.g., 640 px on ~3000 px PCB boards).
  - Transformer decoders generally require more training data or careful augmentation/regularization to avoid overfitting on small datasets (such as our 420-image board-disjoint PCB train split).
- **Relevance to our project:** Provides our Transformer-based detector (`rtdetr-l`) to compare directly against the CNN baseline (`E0` / `E0_full50` YOLO11n) on the exact same board-disjoint split.

---

## Paper 2: Li & Guo (2025) — FAF-RTDETR-Lite for PCB Defect Detection [2]

- **Citation:** W. Li and K. Guo, "A Lightweight Frequency-Aware RT-DETR for Real-Time PCB Defect Detection," *2025 4th International Conference on Image Processing, Computer Vision and Machine Learning (ICICML)*, 21–23 November 2025. `DOI: 10.1109/ICICML67980.2025.11333506` (IEEE Xplore doc `11333506`).
- **What it does:** Adapts RT-DETR specifically for **small and low-contrast PCB defect inspection**, evaluated on **PKU-PCB** (the exact `PCB_DATASET` used in our project), DeepPCB, and SCUT-PCB7. It introduces three targeted modifications:
  1. **Lightweight Backbone (FasterNet-t0):** replaces RT-DETR's heavy default backbone, cutting FLOPs and parameters by ~50% while slightly improving accuracy.
  2. **AIFI-MSLA (Adaptive Interaction & Frequency-Aware Multi-Scale Linear Attention):** improves same-scale global feature interaction and small-defect texture representation.
  3. **HS-PAN (High-Frequency & Spatial-Perception Path Aggregation Neck):** explicitly emphasizes high-frequency cues via frequency-domain filtering and spatial dependency modeling during top-down fusion.
- **Strengths:**
  - Directly diagnoses and targets vanilla RT-DETR's two biggest weaknesses on PCBs: heavy compute and loss of fine-grained high-frequency cues on tiny defects.
  - On SCUT-PCB7, raises mAP50 / mAP50-95 from 76.4% / 37.7% to **81.0% / 44.3%** while reducing FLOPs by 44.4% and parameters by 39.4%.
  - Bridges classical Digital Image Processing (frequency-domain filtering) with modern Transformer detection.
- **Limitations:**
  - Requires custom architectural modules (FasterNet-t0, AIFI-MSLA, HS-PAN) that are not available out-of-the-box in standard Ultralytics pretrained weights, increasing implementation complexity.
  - Most reported benchmarks on PKU-PCB use image-level splits rather than strict board-disjoint splits, so absolute mAP numbers are not directly comparable to our unseen-board test set.
- **Relevance to our project:** Directly explains *why* vanilla RT-DETR at 640 px struggles with tiny copper-track defects and motivates both our **high-resolution (`1024 px`) ablation** and our **Analysis (Criterion 6)** discussion on future improvements (frequency-aware necks & lightweight backbones).

---

## References

[1] Y. Zhao, W. Lv, S. Xu, J. Wei, G. Wang, Q. Dang, Y. Liu, and J. Chen, "DETRs Beat YOLOs on Real-time Object Detection," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, Jun. 2024, doi: 10.1109/CVPR52733.2024.01605.

[2] W. Li and K. Guo, "A Lightweight Frequency-Aware RT-DETR for Real-Time PCB Defect Detection," in *Proc. 4th Int. Conf. Image Processing, Computer Vision and Machine Learning (ICICML)*, Nov. 2025, doi: 10.1109/ICICML67980.2025.11333506.
