"""TabArena leaderboard
=====================

Bamboo Forest's booster and random forest with their defaults, placed on the
full TabArena-Lite leaderboard (51 datasets), drawn from
``benchmarks/results/tabarena.json``.

``make tabarena`` refreshes the results: Bazel reruns the benchmark (about 20
minutes) only when the library changed; this script only draws them.
"""

import json
from typing import Any

from _gallery import BLUE, DATA, GRID, MUTED, ROOT, TEXT, panels, save

RESULTS = json.loads((ROOT / "benchmarks" / "results" / "tabarena.json").read_text())
ROWS = sorted(RESULTS["leaderboard"], key=lambda r: r["position"])
# Defaults of the libraries the README compares with, labeled as landmarks.
LANDMARKS = (
    "CatBoost (default)",
    "LightGBM (default)",
    "XGBoost (default)",
    "RandomForest (default)",
)


def dots(ax: Any, rows: list[dict[str, Any]], **kw: Any) -> None:
    x = [r["position"] + 1 for r in rows]
    ax.scatter(x, [r["elo"] for r in rows], zorder=3, **kw)
    for xi, r in zip(x, rows, strict=True):
        if r["elo_low"] is not None:
            ax.plot([xi, xi], [r["elo_low"], r["elo_high"]], color=GRID, linewidth=1.0, zorder=1)


def label(
    ax: Any, r: dict[str, Any], dx: float, dy: float, color: str, weight: str = "normal"
) -> None:
    text = f"{r['method']}: {r['elo']:.0f}"
    if r["bamboo_forest"]:
        text += f" (#{r['position'] + 1})"
    ax.annotate(
        text,
        (r["position"] + 1, r["elo"]),
        xytext=(dx, dy),
        textcoords="offset points",
        ha="center" if dx == 0 else "left",
        va="center" if dx else "baseline",
        fontsize=7.5,
        color=color,
        fontweight=weight,
        arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.6, "shrinkB": 4},
    )


fig, (ax,) = panels(1, width=10.0, height=4.6)
others = [r for r in ROWS if not r["bamboo_forest"]]
cpu = [r for r in others if r["hardware"] == "CPU"]
gpu = [r for r in others if r["hardware"] != "CPU"]
dots(ax, cpu, s=14, c=DATA, edgecolors="white", linewidths=0.5, label="other method, CPU")
dots(ax, gpu, s=14, facecolors="white", edgecolors=DATA, linewidths=0.9, label="other method, GPU")
ours = [r for r in ROWS if r["bamboo_forest"]]
dots(ax, ours, s=42, c=BLUE, edgecolors="white", linewidths=0.8, label="Bamboo Forest, defaults")

for k, r in enumerate(ours):
    label(ax, r, 0, 34 + 16 * k, TEXT, "bold")
for k, r in enumerate(r for r in others if r["method"] in LANDMARKS):
    label(ax, r, 0, -30 - 14 * (k % 2), MUTED)
label(ax, ROWS[0], 16, 0, MUTED)

ax.set_xlabel("position on the leaderboard (1 = best)")
ax.set_ylabel("Elo (RandomForest default = 1000)")
ax.grid(axis="y", color=GRID, linewidth=0.6)
ax.set_xlim(0, len(ROWS) + 1)
ax.margins(y=0.12)
ax.legend(fontsize=8, loc="upper right")
fig.suptitle(
    f"TabArena-Lite, {len(ROWS)} methods (line: 95% interval). Other methods: TabArena's "
    f"results, tuned or not. Bamboo Forest {RESULTS['meta']['bamboo_forest']}: plain fit(X, y).",
    color=MUTED,
    fontsize=9,
)
save(fig, "benchmark_tabarena")
