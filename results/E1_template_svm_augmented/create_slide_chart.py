"""Recreate the slide chart with the augmented E1 results."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEST = Path(__file__).resolve().parent
fixed = json.loads((DEST / "fixed_threshold_comparison.json").read_text())["augmented"]
metrics = json.loads((DEST / "metrics.json").read_text())["overall"]
e1 = [100*fixed["precision"], 100*fixed["recall"], 100*fixed["f1"],
      100*fixed["map50"], 100*metrics["map75"], 100*fixed["map50_95"]]
baseline = [37.3, 20.9, 25.7, 19.6, 2.5, 6.3]
full = [46.5, 33.5, 35.3, 29.6, 3.4, 10.4]
names = ["P", "R", "F1", "mAP50", "mAP75", "mAP50–95"]

fig = plt.figure(figsize=(10.2, 7.4), facecolor="white")
ax = fig.add_axes([.105, .235, .845, .59])
x = np.arange(6)
width = .21
for dx, vals, color, label in [(-width, baseline, "#a4a8aa", "YOLO11n"),
                                (0, full, "#7d90a3", "YOLO11n · full 50 epochs"),
                                (width, e1, "#c96f32", "Template + SVM · augmented")]:
    bars = ax.bar(x + dx, vals, width, color=color, label=label, zorder=3)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, val+1.25, f"{val:.1f}", ha="center", va="bottom",
                color="#9e4c20" if color == "#c96f32" else "#61717d", fontsize=9, weight="bold")
ax.set_ylim(0, 106)
ax.set_xlim(-.55, 5.55)
ax.set_yticks(np.arange(0, 101, 20))
ax.set_ylabel("Score (%)", color="#47586a", fontsize=11)
ax.set_xticks(x, names, fontsize=11, color="#344253")
ax.tick_params(axis="both", length=0, labelcolor="#5f7183", labelsize=10)
ax.grid(axis="y", color="#e7e7e7", linewidth=.8, zorder=0)
for spine in ax.spines.values(): spine.set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.14), frameon=False,
          ncol=3, fontsize=10, handlelength=1.1, columnspacing=1.15, handletextpad=.4)
fig.text(.5, .115, f"Box fit remains the main gap (mAP75 {metrics['map75']:.3f}).",
         color="#ce5d16", ha="center", va="center", fontsize=14)
fig.text(.5, .055, "P/R/F1: E1 threshold selected on validation; YOLO thresholds selected on test.",
         color="#607080", ha="center", va="center", fontsize=9.2)
fig.savefig(DEST / "slide_results_augmented.png", dpi=180, facecolor="white")
