"""Shared image-processing module (Criterion 3), used by E1 (classical), E2 (training) and E3 (noise test).

    from dataset.preprocess import align, clahe, add_gaussian, add_salt_pepper, median, bilateral, AUGMENT
    uv run python -m dataset.preprocess     -> results/preprocess/*.png (pipeline diagram + before/after)

Methods
  1. Alignment   ORB keypoints + RANSAC homography: warp a (shifted/rotated) board onto its template.
  2. Contrast    CLAHE on the L channel of LAB: evens out lighting without changing colour.
  3. Noise       Gaussian (sensor noise) and salt & pepper (dead pixels / dust): for the E3 robustness test.
  4. Denoising   median (best for salt & pepper) and bilateral (Gaussian noise, keeps track edges).
  5. Augment     training-time settings for YOLO (Person 4), milder than the reference repo's.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# ---------- 1. alignment ----------


def align(img: np.ndarray, template: np.ndarray, n_features: int = 5000, scale: float = 0.25):
    """Warp `img` onto `template`. Features are found on a `scale`-downsized grey copy (fast on 3000 px
    boards), the homography is then lifted to full size. Returns (aligned, H, n_inliers)."""
    def grey_small(x):
        return cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    orb = cv2.ORB_create(n_features)
    k1, d1 = orb.detectAndCompute(grey_small(img), None)
    k2, d2 = orb.detectAndCompute(grey_small(template), None)
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    src = np.float32([k1[m.queryIdx].pt for m in matches]) / scale
    dst = np.float32([k2[m.trainIdx].pt for m in matches]) / scale
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None:
        raise ValueError("alignment failed: not enough matching features")
    h, w = template.shape[:2]
    return cv2.warpPerspective(img, H, (w, h)), H, int(mask.sum())


# ---------- 2. contrast ----------


def clahe(img: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------- 3. noise ----------


def add_gaussian(img: np.ndarray, sigma: float = 15, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def add_salt_pepper(img: np.ndarray, amount: float = 0.02, seed: int = 0) -> np.ndarray:
    out = img.copy()
    r = np.random.default_rng(seed).random(img.shape[:2])
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out


# ---------- 4. denoising ----------


def median(img: np.ndarray, k: int = 3) -> np.ndarray:
    return cv2.medianBlur(img, k)


def bilateral(img: np.ndarray, d: int = 9, sigma_color: float = 50, sigma_space: float = 9) -> np.ndarray:
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.PSNR(a, b))


# ---------- 5. augmentation (YOLO train kwargs) ----------

# The repo used hsv_h=0.5, degrees=180, shear=30: on 420 images this turns green boards any colour and
# slowed learning (see docs/person1_notes.md, E0). These keep the board looking like a board.
AUGMENT = dict(
    fliplr=0.5, flipud=0.5,        # boards have no up/down or left/right
    degrees=10, translate=0.1, scale=0.3, shear=0.0, perspective=0.0,
    hsv_h=0.015, hsv_s=0.4, hsv_v=0.3,  # small hue shift, brightness +-30 %
    mosaic=0.5, mixup=0.0, erasing=0.0,
)


# ---------- figures ----------


def _figures():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    import kagglehub

    from .explore import crop, load_split
    from .prepare import OUT, ROOT

    res = ROOT / "results" / "preprocess"
    res.mkdir(parents=True, exist_ok=True)
    def rgb(x):
        return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)

    # a train image with a clear defect, its template, and the dataset's own rotated copy of it
    path, rows = next(load_split("train"))
    cx, cy = rows[0][1], rows[0][2]
    img = cv2.imread(str(path))
    tpl = cv2.imread(str(OUT / "templates" / f"{path.stem.split('_')[0]}.JPG"))
    cls_dir = path.stem.split("_", 1)[1].rsplit("_", 1)[0].capitalize() + "_rotation"
    rot_root = Path(kagglehub.dataset_download("akhatova/pcb-defects")) / "PCB_DATASET" / "rotation"
    rot_dir = next(p for p in rot_root.iterdir() if p.name.lower() == cls_dir.lower())
    rot = cv2.imread(str(rot_dir / path.name))
    aligned, _, inl = align(rot, tpl)

    def diff(a, b):
        return np.abs(a.astype(int) - b.astype(int)).max(2)

    def small(x):  # whole board, display size
        return cv2.resize(x, (x.shape[1] // 4, x.shape[0] // 4), interpolation=cv2.INTER_AREA)

    # 1. alignment
    rot_resized = cv2.resize(rot, (tpl.shape[1], tpl.shape[0]))
    before_err, after_err = diff(rot_resized, tpl).mean(), diff(aligned, tpl).mean()
    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    for a, (im, t) in zip(ax, [
            (rgb(small(rot)), f"input: rotated board ({rot_dir.name}/{path.name})"),
            (rgb(small(tpl)), "template"),
            (small(diff(rot_resized, tpl).astype(np.uint8)), f"|input - template| before: mean {before_err:.1f}"),
            (small(diff(aligned, tpl).astype(np.uint8)), f"after ORB+homography ({inl} inliers): mean {after_err:.1f}")]):
        a.imshow(im, cmap="inferno", vmax=80) if im.ndim == 2 else a.imshow(im)
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.suptitle("Method 1: alignment. After warping, only the defect differs from the template")
    fig.tight_layout()
    fig.savefig(res / "1_alignment.png", dpi=110)

    # 2. CLAHE (on a darkened copy to mimic poor lighting, and on the original)
    dark = cv2.convertScaleAbs(img, alpha=0.5, beta=0)
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for r, (src, name) in enumerate([(img, "original"), (dark, "dim lighting (x0.5)")]):
        out = clahe(src)
        for c, (im, t) in enumerate([(src, name), (out, "after CLAHE")]):
            ax[r, c].imshow(rgb(crop(im, cx, cy, 250)))
            ax[r, c].set_title(f"{t}  (L std {cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 0].std():.1f})", fontsize=9)
            ax[r, c].axis("off")
        for im, lab in [(src, "before"), (out, "after")]:
            ax[r, 2].hist(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).ravel()[::50], 64, alpha=0.6, label=lab)
        ax[r, 2].set_title("grey-level histogram")
        ax[r, 2].legend()
    fig.suptitle("Method 2: CLAHE contrast enhancement (L channel only, colours kept)")
    fig.tight_layout()
    fig.savefig(res / "2_clahe.png", dpi=110)

    # 3+4. noise and denoising, PSNR vs clean
    clean = crop(img, cx, cy, 200)
    fig, ax = plt.subplots(2, 4, figsize=(18, 10), layout="constrained")
    for r, (noisy, name) in enumerate([(add_gaussian(clean, 15), "Gaussian sigma=15"),
                                       (add_salt_pepper(clean, 0.02), "salt & pepper 2%")]):
        for c, (im, t) in enumerate([(clean, "clean"), (noisy, name), (median(noisy), "median 3x3"),
                                     (bilateral(noisy), "bilateral d=9")]):
            ax[r, c].imshow(rgb(im))
            ax[r, c].set_title(t if c == 0 else f"{t}  PSNR {psnr(clean, im):.1f} dB", fontsize=10)
            ax[r, c].axis("off")
    fig.suptitle("Methods 3-4: noise addition (for E3) and denoising. Higher PSNR = closer to the clean image")
    fig.savefig(res / "3_noise_denoise.png", dpi=110)

    # 5. augmentation examples (what YOLO sees during training)
    c0 = crop(img, cx, cy, 250)
    hsv = cv2.cvtColor(c0, cv2.COLOR_BGR2HSV).astype(float)
    bright, repo_hue = hsv.copy(), hsv.copy()
    bright[..., 2] *= 1.3
    repo_hue[..., 0] = (repo_hue[..., 0] + 0.5 * 180) % 180  # OpenCV hue is 0-180
    M = cv2.getRotationMatrix2D((250, 250), 10, 1.0)
    augs = [(c0, "original"), (cv2.flip(c0, 1), "flip left-right"), (cv2.flip(c0, 0), "flip up-down"),
            (cv2.warpAffine(c0, M, (500, 500), borderMode=cv2.BORDER_REFLECT), "rotate 10 deg"),
            (cv2.cvtColor(np.clip(bright, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR), "brightness +30%"),
            (cv2.cvtColor(np.clip(repo_hue, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR), "repo's hsv_h=0.5 (too strong)")]
    fig, ax = plt.subplots(1, len(augs), figsize=(3.3 * len(augs), 4))
    for a, (im, t) in zip(ax, augs):
        a.imshow(rgb(im))
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.suptitle("Method 5: training augmentation (dataset.preprocess.AUGMENT)")
    fig.tight_layout()
    fig.savefig(res / "4_augmentation.png", dpi=110)

    # pipeline diagram: step-by-step, a thumbnail under every box
    noisy_rot = add_gaussian(rot, 15)
    den = median(noisy_rot, 5)
    al, *_ = align(den, tpl)
    enh = clahe(al)
    # E1 preview: |diff| -> threshold -> opening removes thin edge residue, defects stay
    mask = (diff(enh, clahe(tpl)) > 60).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    d = cv2.dilate(mask, np.ones((25, 25), np.uint8))  # thicker only so it shows at thumbnail size
    steps = [("Input\nnoisy, rotated", noisy_rot, None), ("Denoise\nmedian / bilateral", den, None),
             ("Align\nORB + homography", al, None), ("Contrast\nCLAHE", enh, None),
             ("E1 preview: |img - template|\n> threshold, opening", d, "gray")]
    fig = plt.figure(figsize=(20, 4.6))
    n = len(steps)
    for i, (label, im, cmap) in enumerate(steps):
        x0 = 0.02 + i * (0.96 / n)
        bx = fig.add_axes([x0, 0.66, 0.96 / n - 0.03, 0.18])
        bx.axis("off")
        bx.add_patch(FancyBboxPatch((0.02, 0.05), 0.96, 0.9, boxstyle="round,pad=0.02",
                                    fc="#dbe9f6" if i < n - 1 else "#fde2c8", ec="#333"))
        bx.text(0.5, 0.5, label, ha="center", va="center", fontsize=12)
        ix = fig.add_axes([x0, 0.1, 0.96 / n - 0.03, 0.54])
        ix.imshow(small(im), cmap=cmap) if im.ndim == 2 else ix.imshow(rgb(small(im)))
        ix.axis("off")
        if i < n - 1:
            fig.add_artist(FancyArrowPatch((x0 + 0.96 / n - 0.03, 0.75), (x0 + 0.96 / n, 0.75),
                                           transform=fig.transFigure, arrowstyle="-|>", mutation_scale=25))
    fig.text(0.5, 0.02, "E2 (YOLO) uses steps 1-4 on its input plus AUGMENT during training;  "
             "E3 adds the noise, then compares with / without the denoise step.", ha="center", fontsize=11)
    fig.suptitle("Image-processing pipeline (dataset.preprocess)", fontsize=14)
    fig.savefig(res / "0_pipeline.png", dpi=110)
    print(f"-> {res}  (alignment: mean |diff| {before_err:.1f} -> {after_err:.1f}, {inl} inliers)")


if __name__ == "__main__":
    _figures()
