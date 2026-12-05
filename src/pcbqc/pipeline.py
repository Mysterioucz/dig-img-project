"""The code interface each track hands over for the end-to-end demo.

Each owner ships src/<module>/inspector_<method>.py containing a class named
`Inspector` that satisfies the protocol below. Weights and templates are loaded
in __init__, not on every call. The demo runs every module on the same image
and merges the results.
"""
from __future__ import annotations

import time
from typing import Protocol, runtime_checkable

import numpy as np

from .schema import ImageResult, validate_result


@runtime_checkable
class Inspector(Protocol):
    track: str     # module name, e.g. "copper_trace"
    method: str    # "classical" | "yolov8" | ...

    def predict(self, image_bgr: np.ndarray, image_id: str) -> ImageResult:
        """image_bgr: uint8 HxWx3 straight from cv2.imread, original size.
        Must return boxes in THIS image's coordinates."""
        ...


def run_one(inspector: Inspector, image_bgr: np.ndarray, image_id: str) -> ImageResult:
    """Call an inspector, time it, and check the output obeys the contract."""
    t0 = time.perf_counter()
    r = inspector.predict(image_bgr, image_id)
    dt = (time.perf_counter() - t0) * 1000
    if r.runtime_ms is None:
        r.runtime_ms = dt
    H, W = image_bgr.shape[:2]
    if list(r.image_size) != [H, W]:
        raise ValueError(f"{inspector.track}/{inspector.method}: image_size {r.image_size} "
                         f"!= actual {[H, W]}")
    errs = [e for e in validate_result(r) if not e.endswith("(warning)")]
    if errs:
        raise ValueError(f"{inspector.track}/{inspector.method} broke the contract: {errs[:3]}")
    return r


def run_pipeline(inspectors: list[Inspector], image_bgr: np.ndarray, image_id: str) -> dict:
    """Run every track on one board. The board FAILs if any track says FAIL."""
    per_track = [run_one(ins, image_bgr, image_id) for ins in inspectors]
    failed_by = [r.track for r in per_track if r.verdict == "FAIL"]
    return {
        "image_id": image_id,
        "verdict": "FAIL" if failed_by else "PASS",
        "failed_by": failed_by,
        "runtime_ms": sum(r.runtime_ms or 0 for r in per_track),
        "tracks": {r.track: r.to_dict() for r in per_track},
    }


def draw(image_bgr: np.ndarray, merged: dict) -> np.ndarray:
    """Overlay every track's detections, one colour per track, for the demo/slides."""
    import cv2
    colors = {"copper_trace": (0, 0, 255), "component_presence": (0, 165, 255), "resistor_value": (255, 0, 255)}
    out = image_bgr.copy()
    for t, r in merged["tracks"].items():
        for d in r["detections"]:
            x1, y1, x2, y2 = map(int, d["bbox"])
            cv2.rectangle(out, (x1, y1), (x2, y2), colors.get(t, (0, 255, 0)), 2)
            txt = f"{t}:{d['label']} {d['score']:.2f}"
            if "value_ohm" in d.get("attrs", {}):
                txt += f" {d['attrs']['value_ohm']:g}ohm"
            cv2.putText(out, txt, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        colors.get(t, (0, 255, 0)), 1, cv2.LINE_AA)
    banner = (0, 0, 200) if merged["verdict"] == "FAIL" else (0, 150, 0)
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), banner, -1)
    cv2.putText(out, f"{merged['verdict']}  {merged['failed_by']}  {merged['runtime_ms']:.0f} ms",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out
