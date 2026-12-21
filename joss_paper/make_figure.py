"""
Draws figure.png for the JOSS paper: an overview of how data from a system
reach Syntropy's estimators and, through them, the information measures.

Run from this folder with:  python make_figure.py
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#191919"
INK_2 = "#666666"
NEUTRAL = "#8c8c8c"
DISCRETE = "#d6403f"
CONTINUOUS = "#257de0"
MIXED = "#8e44ad"


def tint(color: str, amount: float = 0.14) -> tuple[float, float, float]:
    """Mixes a color with white, for box fills."""
    rgb = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(1 - amount * (1 - c) for c in rgb)


def box(ax, x, y, w, h, title, subtitle=None, color=NEUTRAL, mono=True, size=9,
        offset=0.11, sub_offset=0.24):
    """A rounded box centered on (x, y), with a title and an optional subtitle."""
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.08",
            facecolor=tint(color),
            edgecolor=color,
            linewidth=1.5,
        )
    )
    if subtitle is None:
        ax.text(x, y, title, ha="center", va="center", fontsize=size, color=INK,
                fontweight="bold")
    else:
        ax.text(x, y + offset, title, ha="center", va="center", fontsize=size,
                color=INK, fontweight="bold")
        ax.text(x, y - sub_offset + offset, subtitle, ha="center", va="center", fontsize=7.5,
                color=INK_2, family="monospace" if mono else None)


def arrow(ax, start, end, color=NEUTRAL):
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11,
                        color=color, linewidth=1.3, shrinkA=0, shrinkB=0)
    )


fig, ax = plt.subplots(figsize=(7.2, 4.7))
ax.set_xlim(0, 7.2)
ax.set_ylim(0.3, 5.0)
ax.axis("off")

# 1. The system and the data collected from it.
box(ax, 3.3, 4.55, 3.0, 0.6, "Complex system",
    "brain, climate, economy, ...", mono=False, size=10)

y_data = 3.55
x_discrete, x_continuous = 1.2, 5.4
box(ax, x_discrete, y_data, 2.3, 0.6, "Discrete data", "states, symbols, spikes",
    color=DISCRETE, mono=False, size=10)
box(ax, x_continuous, y_data, 2.3, 0.6, "Continuous data", "real-valued signals",
    color=CONTINUOUS, mono=False, size=10)
arrow(ax, (2.7, 4.25), (1.5, y_data + 0.3))
arrow(ax, (3.9, 4.25), (5.1, y_data + 0.3))

# 2. The estimators, one box per branch of the package.
y_est = 2.25
w_est, h_est = 1.08, 0.5
estimators = [
    (0.6, "Naive/MLE", DISCRETE),
    (1.8, "Corrected", DISCRETE),
    (3.0, "Mixed", MIXED),
    (4.2, "Gaussian", CONTINUOUS),
    (5.4, "KNN", CONTINUOUS),
    (6.6, "Neural", CONTINUOUS),
]

for x, title, color in estimators:
    box(ax, x, y_est, w_est, h_est, title, color=color, size=9)

top = y_est + h_est / 2
bottom = y_est - h_est / 2
for x, _, color in estimators:
    if color == DISCRETE:
        arrow(ax, (x_discrete, y_data - 0.3), (x, top), DISCRETE)
    elif color == CONTINUOUS:
        arrow(ax, (x_continuous, y_data - 0.3), (x, top), CONTINUOUS)
# Mixed estimators take both kinds of data.
arrow(ax, (1.9, y_data - 0.3), (2.85, top), DISCRETE)
arrow(ax, (4.6, y_data - 0.3), (3.15, top), CONTINUOUS)

# 3. All estimators converge on the same information measures.
y_meas = 1.0
box(ax, 3.6, y_meas, 7.0, 0.95, "", color=NEUTRAL)
ax.text(3.6, y_meas + 0.25, "Information-theoretic measures",
        ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
ax.text(3.6, y_meas - 0.02,
        "entropy  ·  mutual information  ·  total and dual total correlation",
        ha="center", va="center", fontsize=8.5, color=INK)
ax.text(3.6, y_meas - 0.26,
        "O- and S-information  ·  information decompositions (PID, PED, GID, ΦID)",
        ha="center", va="center", fontsize=8.5, color=INK)
for x, _, color in estimators:
    arrow(ax, (x, bottom), (x, y_meas + 0.48), color)

fig.savefig("figure.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
