"""Method overview figure for the EEG foundation-model proposal."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
INK, INK2 = "#1a1a1a", "#555555"
FROZEN, TRAIN, DATA, PLAIN = "#e7eef7", "#fde9d6", "#eef3e6", "#ffffff"
E_FROZEN, E_TRAIN, E_DATA = "#4a6fa5", "#c8641e", "#5f7f3a"


def box(ax, x, y, w, h, text, face, edge, size=7.6, weight="normal", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=face, ec=edge, lw=1.0, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, fontweight=weight, linespacing=1.25)


def arrow(ax, p0, p1, color=INK2, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=1.0, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


fig, ax = plt.subplots(figsize=(7.1, 3.7))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.2)
ax.axis("off")

# Top row: the three training stages.
ax.text(0.15, 4.95, "Training stages", fontsize=8.2, fontweight="bold", color=INK, va="center")
box(ax, 0.15, 3.85, 2.75, 0.85, "Stage 0 (already done)\nSelf-supervised pretraining\nabout 2,500 h of general EEG", FROZEN, E_FROZEN)
box(ax, 3.6, 3.85, 2.75, 0.85, "Stage 1 (proposed)\nIntermediate fine-tuning\nother open dementia EEG sets", DATA, E_DATA)
box(ax, 7.05, 3.85, 2.8, 0.85, "Stage 2\nFine-tuning on ADFTD-RS\nsubject-wise 60 / 20 / 20 split", DATA, E_DATA)
arrow(ax, (2.9, 4.27), (3.6, 4.27))
arrow(ax, (6.35, 4.27), (7.05, 4.27))

# Bottom row: the model on one window.
ax.text(0.15, 3.35, "Model, applied to one window", fontsize=8.2, fontweight="bold", color=INK, va="center")
box(ax, 0.15, 1.75, 1.45, 1.25, "EEG window\n19 channels\n2 s at 200 Hz", PLAIN, INK2)
box(ax, 2.0, 1.75, 1.35, 1.25, "1 s patches\n2 per channel\n38 tokens", PLAIN, INK2)
box(ax, 3.75, 1.75, 2.1, 1.25, "Pretrained EEG\nfoundation model\n(frozen)", FROZEN, E_FROZEN, weight="bold")
box(ax, 3.95, 1.2, 1.7, 0.42, "LoRA adapters (trained)", TRAIN, E_TRAIN, size=7.2)
box(ax, 6.25, 1.75, 1.35, 1.25, "Classifier\nhead\n(trained)", TRAIN, E_TRAIN)
box(ax, 8.0, 1.75, 1.85, 1.25, "Window prediction\nAD / FTD / HC\nor AD / HC", PLAIN, INK2)
for x0, x1 in ((1.6, 2.0), (3.35, 3.75), (5.85, 6.25), (7.6, 8.0)):
    arrow(ax, (x0, 2.37), (x1, 2.37))
arrow(ax, (4.8, 1.62), (4.8, 1.75), color=E_TRAIN)

# Subject-level aggregation.
box(ax, 6.25, 0.2, 3.6, 0.7, "Subject prediction: average over all of a\nsubject's windows (also used in the training loss)", TRAIN, E_TRAIN, size=7.2)
arrow(ax, (8.92, 1.75), (8.92, 0.9))

# Legend.
for i, (label, face, edge) in enumerate((("pretrained, frozen", FROZEN, E_FROZEN), ("trained in this work", TRAIN, E_TRAIN), ("labeled data", DATA, E_DATA))):
    ax.add_patch(FancyBboxPatch((0.2, 0.75 - 0.3 * i), 0.28, 0.17, boxstyle="round,pad=0.01,rounding_size=0.04", fc=face, ec=edge, lw=0.9))
    ax.text(0.6, 0.835 - 0.3 * i, label, fontsize=7.2, color=INK2, va="center")

fig.savefig(OUT / "fig_method.png", dpi=220, bbox_inches="tight", facecolor="white")
print("wrote", OUT / "fig_method.png")
