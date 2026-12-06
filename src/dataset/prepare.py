"""Download Kaggle PCB_DATASET, convert VOC -> YOLO, make a board-disjoint split.

    uv run python -m dataset.prepare

Every image is a synthetic defect on one of 10 template boards (filename prefix,
e.g. 04_short_07.jpg -> board 04 -> templates/04.JPG). All images of a board go
to ONE split, so the test boards are never seen in training (no leakage).

The board assignment is saved in data/splits.json (commit it). If that file
exists it is reused, so everyone gets the same split.
"""
from __future__ import annotations

import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "pcb"
SPLIT_FILE = ROOT / "data" / "splits.json"
SPLITS = ("train", "val", "test")
CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
SEED = 42
HOLDOUT = 0.15  # minimum image share for val and for test


def board_of(stem: str) -> str:
    return stem.split("_")[0]


def voc_to_yolo(xml_path: Path) -> list[tuple[int, float, float, float, float]]:
    root = ET.parse(xml_path).getroot()
    W, H = int(root.findtext("size/width")), int(root.findtext("size/height"))
    rows = []
    for obj in root.iter("object"):
        x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax"))
        rows.append((CLASSES.index(obj.findtext("name").strip().lower()),
                     (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H))
    return rows


def assign_boards(counts: dict[str, int], seed: int = SEED) -> dict[str, list[str]]:
    """Shuffle boards, fill test then val until each holds >= HOLDOUT of images, rest train."""
    boards = sorted(counts)
    random.Random(seed).shuffle(boards)
    total, out, i = sum(counts.values()), {s: [] for s in SPLITS}, 0
    for s in ("test", "val"):
        while sum(counts[b] for b in out[s]) < HOLDOUT * total:
            out[s].append(boards[i])
            i += 1
    out["train"] = boards[i:]
    return {s: sorted(v) for s, v in out.items()}


def main():
    import kagglehub

    src = Path(kagglehub.dataset_download("akhatova/pcb-defects")) / "PCB_DATASET"
    images = sorted((src / "images").glob("*/*.jpg"))
    counts = Counter(board_of(p.stem) for p in images)

    if SPLIT_FILE.exists():
        boards = json.loads(SPLIT_FILE.read_text())["boards"]
        print(f"reusing {SPLIT_FILE.relative_to(ROOT)}")
    else:
        boards = assign_boards(counts)
    split_of = {b: s for s, bs in boards.items() for b in bs}
    assert set(split_of) == set(counts), "split file does not cover every board"

    if OUT.exists():
        shutil.rmtree(OUT)
    stems = {s: [] for s in SPLITS}
    per_class = {s: Counter() for s in SPLITS}
    for img in images:
        s = split_of[board_of(img.stem)]
        rows = voc_to_yolo(src / "Annotations" / img.parent.name / f"{img.stem}.xml")
        for d in ("images", "labels"):
            (OUT / s / d).mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, OUT / s / "images" / img.name)
        (OUT / s / "labels" / f"{img.stem}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in rows))
        stems[s].append(img.stem)
        per_class[s].update(CLASSES[r[0]] for r in rows)

    shutil.copytree(src / "PCB_USED", OUT / "templates")
    (OUT / "data.yaml").write_text(
        f"path: {OUT}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")
    SPLIT_FILE.write_text(json.dumps({"seed": SEED, "boards": boards, **stems}, indent=1) + "\n")

    for s in SPLITS:
        assert all(per_class[s][c] for c in CLASSES), f"{s} is missing a class"
        print(f"{s:5} boards={boards[s]} images={len(stems[s])} boxes={dict(per_class[s])}")


if __name__ == "__main__":
    main()
