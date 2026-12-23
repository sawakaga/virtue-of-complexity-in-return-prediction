"""One look for every thesis figure: fonts, sizes, colors, PDF output."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

TEXT_WIDTH = 6.0  # inches, a full-width figure on an A4 thesis page

INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

# Unordered categories, in fixed order (colorblind-checked as a sequence).
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
# Ordered categories such as lambda: one hue, light (small) to dark (large).
_ORDINAL = ["#84b9f3", "#6aabf1", "#338ced", "#2370cd", "#1b64be", "#0f4a96", "#0a2c5c"]

THESIS_STYLE = {
    "figure.figsize": (TEXT_WIDTH, 3.6),
    "figure.constrained_layout.use": True,
    "font.family": "STIXGeneral",  # Times-like, ships with matplotlib
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.prop_cycle": plt.cycler(color=CATEGORICAL),
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "lines.linewidth": 1.4,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "pdf.fonttype": 42,  # embed editable TrueType fonts
}


def ordinal_colors(levels: Iterable[float]) -> dict[float, str]:
    """Light-to-dark color for each level, smallest level lightest."""
    levels = sorted(set(levels))
    if len(levels) > len(_ORDINAL):
        raise ValueError(f"at most {len(_ORDINAL)} ordered levels can be told apart")
    if len(levels) == 1:
        return {levels[0]: _ORDINAL[-3]}
    step = (len(_ORDINAL) - 1) / (len(levels) - 1)
    return {level: _ORDINAL[round(i * step)] for i, level in enumerate(levels)}


def save_figure(fig: Figure, path: Path) -> Path:
    """Write a vector PDF and release the figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)
    return path
