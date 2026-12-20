# Literature review (Criterion 2): Faster R-CNN and FPN

Model: **E2_frcnn**, Faster R-CNN with a ResNet-50 + FPN backbone. Paper 1 gives the two-stage
design, paper 2 gives the multi-scale features that tiny PCB defects need.
Facts below were checked against the arXiv pages on 2026-12-08.

## 1. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks

**Reference:** S. Ren, K. He, R. Girshick, J. Sun. "Faster R-CNN: Towards Real-Time Object Detection with
Region Proposal Networks." *Advances in Neural Information Processing Systems (NeurIPS)*, 2015.
arXiv:1506.01497. https://arxiv.org/abs/1506.01497

**Problem it solves.** Earlier two-stage detectors (R-CNN, Fast R-CNN) got their candidate regions from a
separate, slow, hand-designed algorithm (Selective Search). Proposals were the bottleneck.

**What it does**
- Adds a **Region Proposal Network (RPN)**: a small network that slides over the CNN feature map. At every
  position it scores a set of **anchor boxes** (several sizes and shapes) as object or background and
  adjusts their coordinates.
- The RPN and the detection network (Fast R-CNN) **share the same convolutional features**, so proposals are
  almost free (the paper reports about 10 ms for proposals).
- **Stage 2:** for each proposal, RoI pooling extracts a fixed-size feature patch; a head classifies it and
  refines the box. NMS removes duplicates.

**Reported results (abstract):** with VGG-16 the whole system runs at **5 FPS on a GPU** and achieves
state-of-the-art accuracy on **PASCAL VOC 2007, 2012 and MS COCO with only 300 proposals per image**. In the
ILSVRC and COCO 2015 competitions, Faster R-CNN and the RPN were the basis of the 1st-place entries in
several tracks.

**Strengths**
- Accurate, tight boxes: the second stage looks at each candidate again.
- Handles a large background well: the RPN throws away most empty regions before classification. This
  suits PCBs, where each defect covers under 0.1 % of the board.
- End-to-end trainable, widely used, available pretrained (torchvision).

**Limitations**
- Slower than one-stage detectors (YOLO): two stages and per-region processing. 5 FPS in the paper.
- The original version uses a **single feature map**, so very small objects are often missed (fixed by FPN).
- Hand-designed anchors and NMS add settings to tune. We had to shrink the anchors for our defects.

## 2. Feature Pyramid Networks for Object Detection (FPN)

**Reference:** T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, S. Belongie. "Feature Pyramid
Networks for Object Detection." *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*,
2017. arXiv:1612.03144. https://arxiv.org/abs/1612.03144

**Problem it solves.** In a CNN, deep layers know *what* objects are but have low resolution; shallow layers
have high resolution but weak meaning. Small objects need both.

**What it does**
- "A **top-down architecture with lateral connections** is developed for building high-level semantic
  feature maps at all scales": deep features are upsampled and added to the higher-resolution features of
  earlier layers.
- The result is a **pyramid of feature maps** (in our model P2–P6), all with strong features. Each object
  is handled at the level that matches its size: small objects on the finest level, with small anchors.

**Reported results**
- Faster R-CNN with ResNet-50 on COCO minival (Table 3), FPN vs the single-scale baseline on conv4:
  **AP 31.6 → 33.9**, **AP50 53.1 → 56.9**, **small-object AP 13.2 → 17.8**.
- Abstract: state-of-the-art **single-model** results on COCO "without bells and whistles", beating all
  single-model entries including the COCO 2016 winners. (The arXiv abstract gives 5 FPS on a GPU and the
  HTML version 6 FPS; check the PDF before quoting the speed.)

**Strengths**
- Large gain on small objects at little extra cost: exactly the PCB case (our defects are ~23 px after
  resizing).
- General idea reused by most later detectors (YOLO's "neck", RT-DETR's multi-scale encoder).

**Limitations**
- Extra memory and computation compared with a single feature map.
- Tiny objects still need enough input resolution: shrink the image too much and the defect disappears
  before any pyramid level sees it.

## Details we use, checked in the PDFs

- Faster R-CNN (arXiv:1506.01497v3): anchors are "3 scales with box areas of 128², 256², and 512² pixels,
  and 3 aspect ratios of 1:1, 1:2, and 2:1", so k = 9 per position (Sec. 3.3); images re-scaled so the
  short side is s = 600; 300 proposals at test time; about 200 ms per image on COCO.
- FPN (arXiv:1612.03144v2): one anchor scale per level, areas 32²…512² on P2…P6, 3 ratios (Sec. 4.1);
  RoI-to-level rule, Eq. (1): k = ⌊k0 + log2(√(wh)/224)⌋ with k0 = 4; short side 800 px; RoI features
  7×7 followed by two 1024-d fc layers.
- Figures cropped from the PDFs: `docs/frcnn/figures/paper/` (Ren Fig. 2, Fig. 3 left; Lin Fig. 1, 2, 3).
  Paired with our model in `paper_pipeline_map.png`, `paper_vs_ours_anchors.png`, `paper_vs_ours_fpn.png`.

## Summary table (for the slide)

| Paper | Method | Strengths | Limitations |
|---|---|---|---|
| Ren et al., NeurIPS 2015 (Faster R-CNN) | Two-stage: an anchor-based Region Proposal Network shares backbone features with the detector; stage 2 classifies and refines each region | Accurate boxes; filters background; SOTA on VOC 2007/2012 and COCO with 300 proposals; basis of COCO/ILSVRC 2015 winners | 5 FPS (VGG-16); weak on small objects with one feature map; anchors and NMS to tune |
| Lin et al., CVPR 2017 (FPN) | Top-down pathway + lateral connections build a multi-scale feature pyramid; objects detected at the level matching their size | Small-object AP 13.2 → 17.8 in Faster R-CNN (COCO); SOTA single model; cheap | More memory and compute; still needs enough input resolution |

## How they show up in our results

- **Two stages (paper 1):** very high recall (95 % of test defects at confidence 0.25) and almost no
  confusion between defect types, but 4.7 FPS vs 15.3 FPS for the YOLO baseline on the same GPU.
- **FPN + small anchors (paper 2):** test mAP50 0.857 vs 0.296 for the baseline, on defects that are only
  ~23 px wide in the model's input.
- **Limitation seen in our data:** loose boxes on tiny objects (mAP75 0.311 vs mAP50 0.857).

Details and numbers: `docs/frcnn/presentation_notes.md`.

## References (MLA 9)

Lin, Tsung-Yi, et al. "Feature Pyramid Networks for Object Detection." *Proceedings of the IEEE Conference on
Computer Vision and Pattern Recognition (CVPR)*, 2017, pp. 2117–2125. *arXiv*, arxiv.org/abs/1612.03144.

Ren, Shaoqing, et al. "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks."
*Advances in Neural Information Processing Systems*, vol. 28, 2015, pp. 91–99. *arXiv*, arxiv.org/abs/1506.01497.

Figure credit lines for slides: "Figure: Ren et al. (2015), Fig. 3" / "Figure: Lin et al. (2017), Fig. 3".
