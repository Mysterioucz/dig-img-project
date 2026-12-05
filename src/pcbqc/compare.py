"""Collect every results/<module>/<method>/metrics.json into one comparison table.

    python -m pcbqc.compare results/ > comparison.md
    python -m pcbqc.compare results/ --csv comparison.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

COLS = [
    ("module", lambda m: m["track"]),
    ("method", lambda m: m["method"]),
    ("n_img", lambda m: m["n_images"]),
    ("mAP50", lambda m: m["detection"]["map50"]),
    ("P", lambda m: m["detection"]["micro_precision"]),
    ("R", lambda m: m["detection"]["micro_recall"]),
    ("F1", lambda m: m["detection"]["micro_f1"]),
    ("defect_recall", lambda m: m["verdict"]["defect_recall"]),
    ("false_alarm", lambda m: m["verdict"]["false_alarm_rate"]),
    ("value_acc", lambda m: m["attributes"].get("value_ohm", {}).get("accuracy")),
    ("ms/img", lambda m: (m["runtime_ms"] or {}).get("mean")),
]


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.1f}" if v > 1.5 else f"{v:.3f}"
    return str(v)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--csv")
    args = ap.parse_args(argv)
    rows = []
    for p in sorted(Path(args.root).glob("*/*/metrics.json")):
        m = json.loads(p.read_text())
        rows.append([f(m) for _, f in COLS])
    if not rows:
        sys.exit(f"no metrics.json under {args.root}/<module>/<method>/")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([c for c, _ in COLS])
            w.writerows(rows)
    print("| " + " | ".join(c for c, _ in COLS) + " |")
    print("|" + "|".join("---" for _ in COLS) + "|")
    for r in rows:
        print("| " + " | ".join(_fmt(v) for v in r) + " |")


if __name__ == "__main__":
    main()
