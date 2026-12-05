"""Copy to src/<module>/inspector_<method>.py
(e.g. src/copper_trace/inspector_classical.py) and fill in predict().

Run on the test split (from the repo root, after `uv sync`):
    uv run python -m copper_trace.inspector_classical --images data/raw/copper_trace/images \
        --split data/splits/copper_trace.json \
        --golden-dir data/golden/copper_trace \
        --out results/copper_trace/classical/predictions.jsonl
Then:
    uv run python -m pcbqc.validate results/copper_trace/classical/predictions.jsonl \
        --gt data/gt/copper_trace.jsonl --split data/splits/copper_trace.json
    uv run python -m pcbqc.evaluate --gt data/gt/copper_trace.jsonl \
        --pred results/copper_trace/classical/predictions.jsonl --split data/splits/copper_trace.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pcbqc import DEFECT_LABELS, Detection, ImageResult, write_jsonl  # noqa: E402
from pcbqc.pipeline import run_one  # noqa: E402


class Inspector:
    track = "copper_trace"  # <- change: copper_trace | component_presence | resistor_value
    method = "classical"    # <- change: classical | yolov8 | resnet | sam | ...

    def __init__(self, golden_dir: str | None = None, score_thr: float = 0.25):
        # Load weights / BOM here, ONCE.
        self.golden_dir = Path(golden_dir) if golden_dir else None
        self.score_thr = score_thr

    def golden_for(self, image_id: str) -> np.ndarray | None:
        """<golden_dir>/<image_id>.png first, then <golden_dir>/<board_id>.png
        (board_id = text before the first "_", e.g. "01" for "01_short_07")."""
        if self.golden_dir is None:
            return None
        for stem in (image_id, image_id.split("_")[0]):
            for ext in (".png", ".jpg", ".jpeg", ".bmp"):
                p = self.golden_dir / f"{stem}{ext}"
                if p.exists():
                    return cv2.imread(str(p))
        return None

    def predict(self, image_bgr: np.ndarray, image_id: str) -> ImageResult:
        H, W = image_bgr.shape[:2]
        dets: list[Detection] = []

        # ---- your method goes here ------------------------------------------
        # Rules:
        #  * bbox = [x1, y1, x2, y2] in pixels of image_bgr (NOT resized, NOT warped).
        #    Registered to a template? use pcbqc.convert.unwarp_bbox.
        #    YOLO? pcbqc.convert.from_ultralytics already maps back.
        #  * label must be one of pcbqc.LABELS[self.track]
        #  * score in [0, 1]; give classical methods a real confidence if you can
        #  * Track C: attrs={"bands": [...], "value_ohm": 1000.0, "expected_ohm": 1000.0}
        # ---------------------------------------------------------------------

        verdict = "FAIL" if any(d.label in DEFECT_LABELS[self.track] and d.score >= self.score_thr
                                for d in dets) else "PASS"
        return ImageResult(image_id=image_id, track=self.track, method=self.method,
                           image_size=[H, W], verdict=verdict, detections=dets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder with <image_id>.<ext>")
    ap.add_argument("--split", required=True)
    ap.add_argument("--subset", default="test")
    ap.add_argument("--golden-dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ids = json.loads(Path(args.split).read_text())[args.subset]
    files = {p.stem: p for p in Path(args.images).iterdir()
             if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}}
    ins = Inspector(golden_dir=args.golden_dir)
    results = []
    for i, iid in enumerate(ids, 1):
        img = cv2.imread(str(files[iid]))
        results.append(run_one(ins, img, iid))  # times it and checks the contract
        if i % 50 == 0:
            print(f"{i}/{len(ids)}")
    n = write_jsonl(args.out, results)
    print(f"wrote {n} results -> {args.out}")


if __name__ == "__main__":
    main()
