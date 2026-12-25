"""Isolation forest variants
=========================

Anomaly scores of the isolation forest variants on two round clusters.
"""

import numpy as np

import bamboo_forest
from _gallery import DATA, MUTED, SEQUENTIAL, bare, grid2d, panels, save

rng = np.random.default_rng(0)
X = np.vstack([rng.normal(-2.0, 0.6, (300, 2)), rng.normal(2.0, 0.6, (300, 2))])

methods = {
    "Standard (axis-parallel cuts)": "standard",
    "Extended (random hyperplanes)": "extended",
    "Generalized (cuts in range)": "generalized",
}
gx, gy, grid = grid2d((-5.5, -5.5), (5.5, 5.5))
fig, axes = panels(3)
for ax, (name, method) in zip(axes, methods.items(), strict=True):
    model = bamboo_forest.IsolationForest(n_estimators=300, method=method).fit(X)
    anomaly = -model.score_samples(grid).reshape(gx.shape)
    ax.contourf(gx, gy, anomaly, levels=14, cmap=SEQUENTIAL)
    ax.scatter(*X.T, s=5, c=DATA, edgecolors="white", linewidths=0.3)
    ax.set_title(name)
    bare(ax)
fig.suptitle(
    "Anomaly score (darker = more anomalous); axis-parallel cuts leave lighter bands "
    "through the empty corners (-2, 2) and (2, -2)",
    color=MUTED,
    fontsize=9,
)
save(fig, "isolation_forest")
