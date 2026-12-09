"""Draw test-set confusion matrices for the two validation-selected E1 thresholds."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from dataset.evaluate import RESULTS, iou, read_boxes
from dataset.prepare import CLASSES, OUT


def confusion(pred_dir, cutoff):
    labels = OUT / "test" / "labels"
    truth_files = sorted(labels.glob("*.txt"))
    assert {p.name for p in truth_files} == {p.name for p in pred_dir.glob("*.txt")}
    matrix = np.zeros((7, 7), dtype=int)
    for path in truth_files:
        gt, pred = read_boxes(path), read_boxes(pred_dir / path.name)
        pred = pred[pred[:, 5] >= cutoff]
        pairs = []
        if len(gt) and len(pred):
            overlaps = iou(pred[:, 1:5], gt[:, 1:5])
            pairs = sorted(((float(overlaps[p, g]), p, g)
                            for p, g in zip(*np.where(overlaps >= .5))), reverse=True)
        used_pred, used_gt = set(), set()
        for _, p, g in pairs:
            if p not in used_pred and g not in used_gt:
                matrix[int(pred[p, 0]), int(gt[g, 0])] += 1
                used_pred.add(p)
                used_gt.add(g)
        for p in set(range(len(pred))) - used_pred:
            matrix[int(pred[p, 0]), 6] += 1
        for g in set(range(len(gt))) - used_gt:
            matrix[6, int(gt[g, 0])] += 1
    return matrix


def draw(matrix, title, cutoff, path):
    ink, teal, orange, background = '#172a41', '#087184', '#d3642b', '#f7f4ed'
    cmap = LinearSegmentedColormap.from_list('pcb', ['#edf2ef', '#a8cdd0', '#087184', '#073d50'])
    names = ['Missing hole', 'Mouse bite', 'Open circuit', 'Short', 'Spur', 'Spurious copper', 'Background']
    fig = plt.figure(figsize=(14.4, 8.4), facecolor=background)
    fig.text(.065, .94, title, color=ink, fontsize=25, fontweight='bold')
    fig.text(.065, .90, f'Test set · IoU ≥ 0.50 · validation-selected confidence ≥ {cutoff:.8f}',
             color='#5e7589', fontsize=13)
    ax = fig.add_axes([.22, .24, .57, .62], facecolor=background)
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=matrix[:6, :6].max())
    for i in range(7):
        for j in range(7):
            value = matrix[i, j]
            ax.text(j, i, str(value), ha='center', va='center', fontsize=13,
                    fontweight='bold' if i == j and i < 6 else 'normal',
                    color='white' if value >= 60 else ink)
    ax.set_xticks(range(7), names, rotation=35, ha='right', rotation_mode='anchor', fontsize=10)
    ax.set_yticks(range(7), names, fontsize=10)
    ax.tick_params(length=0, pad=7)
    ax.set_xticks(np.arange(-.5, 7, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 7, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.3)
    ax.tick_params(which='minor', bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel('GROUND TRUTH', color=ink, fontweight='bold', fontsize=12, labelpad=10)
    ax.set_ylabel('PREDICTED', color=ink, fontweight='bold', fontsize=12, labelpad=10)
    correct = np.trace(matrix[:6, :6])
    wrong = matrix[:6, :6].sum() - correct
    missed = matrix[6, :6].sum()
    extra = matrix[:6, 6].sum()
    fig.text(.77, .80, 'HOW TO READ', color=ink, fontsize=13, fontweight='bold')
    fig.text(.77, .72, f'{correct}  correct class', color=teal, fontsize=16, fontweight='bold')
    fig.text(.77, .66, f'{wrong}  wrong class', color=ink, fontsize=14)
    fig.text(.77, .60, f'{missed}  missed regions', color=orange, fontsize=14)
    fig.text(.77, .54, f'{extra}  extra boxes', color=orange, fontsize=14)
    fig.text(.77, .42, 'Diagonal: correct class\nLast row: missed regions\nLast column: extra boxes',
             color='#5e7589', fontsize=11, linespacing=1.7)
    fig.text(.065, .025, 'Counts of matched defects and unmatched boxes; matching ignores class and uses IoU ≥ 0.50.',
             color='#5e7589', fontsize=10)
    fig.savefig(path, dpi=180, facecolor=background)
    plt.close(fig)


def main():
    for folder, title, cutoff in [
        ('E1_template_svm', 'E1 · Confusion Matrix', .82802158),
        ('E1_template_svm_augmented', 'E1 + Augmentation · Confusion Matrix', .39448853),
    ]:
        result = RESULTS / folder
        matrix = confusion(result / 'preds', cutoff)
        assert matrix[:, :6].sum() == 728
        path = result / 'confusion_matrix_validation_cutoff.png'
        draw(matrix, title, cutoff, path)
        print(json.dumps({'path': str(path), 'cutoff': cutoff, 'matrix': matrix.tolist(),
                          'correct': int(np.trace(matrix[:6, :6])),
                          'wrong_class': int(matrix[:6, :6].sum() - np.trace(matrix[:6, :6])),
                          'missed': int(matrix[6, :6].sum()), 'extra': int(matrix[:6, 6].sum())}))


if __name__ == '__main__':
    main()
