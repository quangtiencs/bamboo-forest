"""Shared style and output helpers of the feature scripts (not an example itself)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Categorical slots, in this order only.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
DATA = "#9c9c9c"

#: Magnitude (densities, anomaly scores): one hue, light to dark.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
#: Probability of class 1 against class 0: two poles and a gray midpoint.
DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#6aabf1", "#cce3fd", "#f3f3f3", "#f8c8c8", "#ee8a8a"]
)
CLASS_COLORS = ("#1757ac", "#b8292a")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "docs" / "_static" / "gallery"


def style() -> None:
    """Quiet axes: thin spines, light grid, text in text colors."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "font.size": 9.5,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": TEXT,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
        }
    )


def panels(n: int, *, width: float = 3.6, height: float = 3.4, **kw: Any) -> tuple[Any, Any]:
    """Create a row of `n` panels."""
    style()
    fig, axes = plt.subplots(1, n, figsize=(width * n, height), layout="constrained", **kw)
    return fig, np.atleast_1d(axes)


def grid2d(lo: tuple[float, float], hi: tuple[float, float], n: int = 200) -> tuple[Any, ...]:
    """Return a regular `n x n` grid: the two mesh arrays and the `(n*n, 2)` points."""
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n))
    return gx, gy, np.column_stack([gx.ravel(), gy.ravel()])


def bare(ax: Any) -> None:
    """Turn `ax` into a map panel: no ticks, equal aspect."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def save(fig: Any, name: str) -> Path | None:
    """Write `name.png` to the directory given as first argument, else the README gallery.

    Inside a documentation build (sphinx-gallery) the figure stays open for the
    gallery to capture, and nothing is written.
    """
    if "sphinx_gallery" in sys.modules:
        return None
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(path)
    return path
