"""Reproduce the slide-style E1 augmented confusion matrix from test predictions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from dataset.evaluate import RESULTS
from E1.visualize_template_confusion import confusion

result = RESULTS / 'E1_template_svm_augmented'
cutoff = .39448853
m = confusion(result / 'preds', cutoff)
correct = int(np.trace(m[:6, :6]))
wrong = int(m[:6, :6].sum() - correct)
missed = int(m[6, :6].sum())
extra = int(m[:6, 6].sum())
assert (correct, wrong, missed, extra) == (681, 18, 29, 51)
assert m[:, :6].sum() == 728

names_x = ['Missing\nhole', 'Mouse\nbite', 'Open\ncircuit', 'Short', 'Spur', 'Spurious\nCu', 'BG']
names_y = ['Missing hole', 'Mouse bite', 'Open circuit', 'Short', 'Spur', 'Spurious Cu', 'BG']
ink, muted, purple = '#17243b', '#687b92', '#9a51ff'
cmap = LinearSegmentedColormap.from_list('paper', ['#f8f6f2', '#eeded2', '#d78650', '#a8451e'])
fig = plt.figure(figsize=(10, 7), facecolor='white')
fig.add_artist(Rectangle((.035, .125), .70, .835, transform=fig.transFigure,
                         fill=False, edgecolor=purple, linewidth=2.7))
fig.text(.385, .90, 'E1 confusion matrix', ha='center', color=ink,
         fontsize=19, fontweight='bold')
fig.text(.385, .865, 'Confidence ≥ 0.394 (validation)     IoU ≥ 0.50',
         ha='center', color=muted, fontsize=11)
ax = fig.add_axes([.205, .31, .45, .52])
ax.imshow(m, cmap=cmap, vmin=0, vmax=130)
for i in range(7):
    for j in range(7):
        value = m[i, j]
        if value:
            ax.text(j, i, str(value), ha='center', va='center', fontsize=13,
                    fontweight='bold', color='white' if value >= 60 else ink)
ax.set_xticks(range(7), names_x, fontsize=9, color=ink)
ax.set_yticks(range(7), names_y, fontsize=10, color=muted)
ax.tick_params(length=0, pad=4)
ax.set_xticks(np.arange(-.5, 7, 1), minor=True)
ax.set_yticks(np.arange(-.5, 7, 1), minor=True)
ax.grid(which='minor', color='white', linewidth=1.4)
ax.tick_params(which='minor', bottom=False, left=False)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_xlabel('Ground truth', fontsize=11, color=ink, fontweight='bold', labelpad=6)
ax.set_ylabel('Predicted class', fontsize=11, color=ink, fontweight='bold', labelpad=8)
for y, val, label, color in [(.80, wrong, 'wrong class', '#27733b'),
                              (.56, missed, 'missed regions', ink),
                              (.32, extra, 'extra boxes', '#ad3c2b')]:
    fig.text(.77, y, str(val), fontsize=37, color=color, fontweight='bold')
    fig.text(.77, y-.055, label, fontsize=13, color=color, fontweight='bold')
fig.text(.5, .063, f'{correct} correct matches at validation cutoff 0.394',
         ha='center', color='#276c39', fontsize=13, fontweight='bold')
path = result / 'slide_confusion_augmented.png'
fig.savefig(path, dpi=200, facecolor='white')
print(path)
print(m)
