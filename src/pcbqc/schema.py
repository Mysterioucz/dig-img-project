"""PCB-QC interchange format v1.0.

Every module (copper_trace, component_presence, resistor_value) writes its predictions in this format, one JSON object
per image per line (JSONL). Ground truth uses the exact same format with
method="gt" and score=1.0, so one evaluator works for every track.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

SCHEMA_VERSION = "1.0"
MODULES = ("copper_trace", "component_presence", "resistor_value")
TRACKS = MODULES  # the JSONL field is called "track"; its value is a module name
VERDICTS = ("PASS", "FAIL")

# ---------------------------------------------------------------------------
# Label vocabulary. LOCK THIS before anyone trains. Changing a label name later
# breaks every results file that was already written.
# ---------------------------------------------------------------------------
LABELS: dict[str, tuple[str, ...]] = {
    # Kaggle PCB Defect Dataset, 6 classes
    "copper_trace": ("missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"),
    # TODO(owner of component_presence): add the component classes your dataset uses
    # (e.g. "resistor", "capacitor", "ic"). The two defect labels below must stay.
    "component_presence": ("missing_component", "broken_lead"),
    # One label; the colour bands and value go in Detection.attrs
    "resistor_value": ("resistor",),
}

# Labels that make a board FAIL. Component classes in B are NOT defects.
DEFECT_LABELS: dict[str, frozenset[str]] = {
    "copper_trace": frozenset(LABELS["copper_trace"]),
    "component_presence": frozenset({"missing_component", "broken_lead"}),
    "resistor_value": frozenset(),  # fails on attrs (value != expected), not on a label
}

# Allowed colour names for track C bands (lowercase, English)
BAND_COLORS = (
    "black", "brown", "red", "orange", "yellow", "green",
    "blue", "violet", "grey", "white", "gold", "silver",
)


@dataclass
class Detection:
    bbox: list[float]                 # [x1, y1, x2, y2], pixels, ORIGINAL image coords
    label: str
    score: float = 1.0                # confidence in [0, 1]
    attrs: dict[str, Any] = field(default_factory=dict)
    polygon: list[list[float]] | None = None  # optional mask outline [[x, y], ...]

    def to_dict(self) -> dict:
        d = {"bbox": [round(float(v), 2) for v in self.bbox], "label": self.label,
             "score": round(float(self.score), 4)}
        if self.attrs:
            d["attrs"] = self.attrs
        if self.polygon is not None:
            d["polygon"] = [[round(float(x), 1), round(float(y), 1)] for x, y in self.polygon]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Detection":
        return cls(bbox=list(d["bbox"]), label=d["label"], score=d.get("score", 1.0),
                   attrs=d.get("attrs", {}) or {}, polygon=d.get("polygon"))


@dataclass
class ImageResult:
    image_id: str                     # filename stem, must match the split file
    track: str                        # module name: "copper_trace" | "component_presence" | "resistor_value"
    method: str                       # "gt" | "classical" | "yolov8" | "resnet" | "sam" | ...
    image_size: list[int]             # [H, W] of the ORIGINAL image
    verdict: str                      # "PASS" | "FAIL" for the whole image
    detections: list[Detection] = field(default_factory=list)
    runtime_ms: float | None = None   # wall time for this image, excluding disk I/O
    version: str = SCHEMA_VERSION

    def to_dict(self) -> dict:
        return {
            "version": self.version, "image_id": self.image_id, "track": self.track,
            "method": self.method, "image_size": list(self.image_size),
            "verdict": self.verdict,
            "runtime_ms": None if self.runtime_ms is None else round(float(self.runtime_ms), 2),
            "detections": [d.to_dict() for d in self.detections],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ImageResult":
        return cls(image_id=str(d["image_id"]), track=d["track"], method=d["method"],
                   image_size=list(d["image_size"]), verdict=d["verdict"],
                   detections=[Detection.from_dict(x) for x in d.get("detections", [])],
                   runtime_ms=d.get("runtime_ms"), version=d.get("version", SCHEMA_VERSION))


def write_jsonl(path: str | Path, results: Iterable[ImageResult]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[ImageResult]:
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield ImageResult.from_dict(json.loads(line))
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{path}:{lineno}: bad record ({e})") from e


def validate_result(r: ImageResult) -> list[str]:
    """Return a list of problems with one record. Empty list = valid."""
    errs: list[str] = []
    if r.version != SCHEMA_VERSION:
        errs.append(f"version {r.version!r} != {SCHEMA_VERSION!r}")
    if r.track not in TRACKS:
        errs.append(f"track {r.track!r} not in {TRACKS}")
        return errs
    if r.verdict not in VERDICTS:
        errs.append(f"verdict {r.verdict!r} not in {VERDICTS}")
    if len(r.image_size) != 2 or any(not isinstance(v, int) or v <= 0 for v in r.image_size):
        errs.append(f"image_size must be [H, W] positive ints, got {r.image_size}")
        return errs
    H, W = r.image_size
    labels = LABELS[r.track]
    has_defect = False
    for i, d in enumerate(r.detections):
        p = f"det[{i}]"
        if d.label not in labels:
            errs.append(f"{p}: label {d.label!r} not in LABELS[{r.track}]")
        if d.label in DEFECT_LABELS[r.track]:
            has_defect = True
        if len(d.bbox) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in d.bbox):
            errs.append(f"{p}: bbox must be 4 finite numbers")
            continue
        x1, y1, x2, y2 = d.bbox
        if not (x2 > x1 and y2 > y1):
            errs.append(f"{p}: bbox must be [x1,y1,x2,y2] with x2>x1, y2>y1 (got {d.bbox}); "
                        "did you write [x,y,w,h]?")
        tol = 2.0
        if x1 < -tol or y1 < -tol or x2 > W + tol or y2 > H + tol:
            errs.append(f"{p}: bbox {d.bbox} outside image {W}x{H}; "
                        "map back from resized/registered coords?")
        if not (0.0 <= d.score <= 1.0):
            errs.append(f"{p}: score {d.score} not in [0, 1]")
        if r.track == "resistor_value" and "bands" in d.attrs:
            bad = [c for c in d.attrs["bands"] if c not in BAND_COLORS]
            if bad:
                errs.append(f"{p}: unknown band colours {bad}")
        if r.track == "resistor_value":
            v, e = d.attrs.get("value_ohm"), d.attrs.get("expected_ohm")
            if v is not None and e is not None and not math.isclose(v, e, rel_tol=1e-6):
                has_defect = True
    if has_defect and r.verdict == "PASS" and r.method != "gt":
        errs.append("verdict is PASS but the image has defect detections (warning)")
    return errs


def iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
