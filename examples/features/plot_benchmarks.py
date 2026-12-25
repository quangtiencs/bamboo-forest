"""Benchmarks on real data
=======================

Default-parameter scores against scikit-learn, CatBoost, LightGBM, XGBoost and
NGBoost on twelve datasets, drawn from ``benchmarks/results/real_data.json``.

Run ``benchmarks/real_data.py`` first to refresh the results (several minutes; it
needs the other libraries); this script only draws them.
"""

import json
from typing import Any

import numpy as np

from _gallery import BLUE, GRID, MUTED, ORANGE, ROOT, TEXT, panels, save

RESULTS = json.loads((ROOT / "benchmarks" / "results" / "real_data.json").read_text())
ROWS = RESULTS["results"]
META = RESULTS["meta"]
OTHER = "#8c8c8c"


def table(task: str) -> tuple[list[str], list[str], dict[tuple[str, str], dict[str, Any]]]:
    """Datasets, libraries (in run order) and results of one task."""
    rows = [
        r
        for r in ROWS
        if (r["task"] == "regression") == (task == "regression") and r["task"] != "probabilistic"
    ]
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    libs = list(dict.fromkeys(r["library"] for r in rows))
    return datasets, libs, {(r["dataset"], r["library"]): r for r in rows}


def dot_panel(ax: Any, title: str, libs: list[str], cells: list[dict[str, Any] | None]) -> None:
    """One dataset: a dot per library at its mean score, a line over the three splits."""
    best = max(np.mean(c["scores"]) for c in cells if c)
    for pos, (lib, cell) in enumerate(zip(libs, cells, strict=True)):
        if cell is None:
            continue
        s = np.array(cell["scores"])
        color = BLUE if lib.startswith("Bamboo") else OTHER
        ax.plot([s.min(), s.max()], [pos, pos], color=color, linewidth=1.2, alpha=0.6)
        ax.scatter([s.mean()], [pos], s=36, c=color, edgecolors="white", linewidths=0.8, zorder=3)
        weight = "bold" if np.isclose(s.mean(), best) else "normal"
        ax.annotate(
            f"{s.mean():.3f}",
            (s.max(), pos),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
            color=TEXT,
            fontweight=weight,
        )
    ax.set_yticks(range(len(libs)), libs)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.margins(x=0.25)


def mean_ranks(datasets: list[str], libs: list[str], cells: dict) -> np.ndarray:
    """Average rank of each library over the datasets (1 = best score)."""
    ranks = []
    for d in datasets:
        means = np.array(
            [np.mean(cells[d, lib]["scores"]) if (d, lib) in cells else np.nan for lib in libs]
        )
        order = (-np.nan_to_num(means, nan=-np.inf)).argsort().argsort() + 1.0
        ranks.append(np.where(np.isnan(means), np.nan, order))
    return np.nanmean(ranks, axis=0)


def task_figure(task: str, name: str, ncols: int) -> None:
    datasets, libs, cells = table(task)
    n = len(datasets) + 1
    nrows = -(-n // ncols)
    fig, axes = panels(ncols, width=3.0, height=2.5 * nrows, squeeze=False)
    fig.clear()
    axes = fig.subplots(nrows, ncols, sharey=True, squeeze=False).ravel()
    for ax, d in zip(axes, datasets, strict=False):
        metric = cells[d, libs[0]]["metric"]
        dot_panel(ax, f"{d} ({metric})", libs, [cells.get((d, lib)) for lib in libs])
    ax = axes[len(datasets)]
    ranks = mean_ranks(datasets, libs, cells)
    colors = [BLUE if lib.startswith("Bamboo") else OTHER for lib in libs]
    ax.barh(range(len(libs)), ranks, color=colors, height=0.6)
    for pos, r in enumerate(ranks):
        ax.annotate(
            f"{r:.1f}",
            (r, pos),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
            color=TEXT,
        )
    ax.set_yticks(range(len(libs)), libs)
    ax.set_title("Mean rank (1 = best)", fontsize=9)
    ax.margins(x=0.2)
    for extra in axes[n:]:
        extra.set_visible(False)
    what = "classification" if task != "regression" else "regression"
    fig.suptitle(
        f"Real-data {what}, every library with its defaults: mean of 3 random "
        f"75/25 splits (line: range). {META['machine']}.",
        color=MUTED,
        fontsize=9,
    )
    save(fig, name)


def probabilistic_figure() -> None:
    rows = [r for r in ROWS if r["task"] == "probabilistic"]
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    libs = list(dict.fromkeys(r["library"] for r in rows))
    cells = {(r["dataset"], r["library"]): r for r in rows}
    fig, axes = panels(2, width=4.2, height=0.5 * len(datasets) + 1.4, sharey=True)
    for k, (key, label) in enumerate(
        (
            ("scores", "held-out NLL of y / sd(y) (lower is better)"),
            ("fit_seconds", "fit time, seconds (log scale)"),
        )
    ):
        ax = axes[k]
        for i, (lib, color) in enumerate(zip(libs, (BLUE, ORANGE), strict=False)):
            vals = [np.mean(cells[d, lib][key]) for d in datasets]
            ax.scatter(
                vals,
                np.arange(len(datasets)) + (i - 0.5) * 0.2,
                s=36,
                c=color,
                edgecolors="white",
                linewidths=0.8,
                label=lib,
                zorder=3,
            )
        ax.set_xlabel(label)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        if key == "fit_seconds":
            ax.set_xscale("log")
    axes[0].set_yticks(range(len(datasets)), datasets)
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle(
        "Probabilistic regression, normal distribution, defaults: Bamboo Forest against NGBoost",
        color=MUTED,
        fontsize=9,
    )
    save(fig, "benchmark_probabilistic")


task_figure("binary", "benchmark_classification", ncols=4)
task_figure("regression", "benchmark_regression", ncols=3)
if any(r["task"] == "probabilistic" for r in ROWS):
    probabilistic_figure()
