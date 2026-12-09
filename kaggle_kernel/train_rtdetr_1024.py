"""Kaggle headless GPU script for E3_rtdetr_1024 (RT-DETR-L @ 1024px, 50 epochs)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
REPO_DIR = WORK / "dig-img-project"
REPO_URL = "https://github.com/Mysterioucz/dig-img-project.git"
BRANCH = "feat/art-rtdetr"
EXP_NAME = "E3_rtdetr_1024"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    t0 = time.time()
    run(["nvidia-smi"])

    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, str(REPO_DIR)])

    # Kaggle GPU image already has PyTorch+CUDA; install ultralytics + kagglehub + local package
    run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "kagglehub", "pyyaml"])
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(REPO_DIR)])

    env_info = subprocess.check_output(
        [sys.executable, "-c", "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"],
        text=True,
    )
    print(env_info.strip(), flush=True)

    run([sys.executable, "-m", "dataset.prepare"], cwd=REPO_DIR)

    # Train RT-DETR-L at 1024px (batch=4 to fit 16GB T4/P100 VRAM safely in FP32)
    run(
        [
            sys.executable,
            "-m",
            "dataset.rtdetr",
            "--train",
            "--exp",
            EXP_NAME,
            "--imgsz",
            "1024",
            "--epochs",
            "50",
            "--batch",
            "4",
        ],
        cwd=REPO_DIR,
    )

    run([sys.executable, "-m", "dataset.evaluate", EXP_NAME], cwd=REPO_DIR)
    run([sys.executable, "-m", "dataset.explore", "--pred", EXP_NAME], cwd=REPO_DIR)

    # Package outputs into /kaggle/working/ for `kaggle kernels output`
    zip_path = WORK / f"{EXP_NAME}_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        wdir = REPO_DIR / "weights"
        if wdir.is_dir():
            for p in wdir.glob(f"{EXP_NAME}*"):
                if p.is_file():
                    zf.write(p, p.relative_to(REPO_DIR))
        rdir = REPO_DIR / "results" / EXP_NAME
        if rdir.is_dir():
            for p in rdir.rglob("*"):
                if p.is_file():
                    zf.write(p, p.relative_to(REPO_DIR))

    # Also copy metrics.json directly to /kaggle/working for quick inspection
    metrics_src = REPO_DIR / "results" / EXP_NAME / "metrics.json"
    if metrics_src.exists():
        shutil.copy2(metrics_src, WORK / f"{EXP_NAME}_metrics.json")
        print("\n=== METRICS ===")
        print(metrics_src.read_text(), flush=True)

    # Clean up repo clone so /kaggle/working only keeps the clean bundle + metrics
    shutil.rmtree(REPO_DIR)
    elapsed = (time.time() - t0) / 60.0
    print(f"\nDONE in {elapsed:.1f} min. Bundle: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
