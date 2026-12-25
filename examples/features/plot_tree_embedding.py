"""Random trees embedding
======================

Totally random trees: a linear model on the leaves separates circles.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

import bamboo_forest
from _gallery import CLASS_COLORS, DIVERGING, MUTED, bare, grid2d, panels, save

rng = np.random.default_rng(0)
n = 600
radius = np.where(rng.random(n) < 0.5, 1.0, 2.0)
angle = rng.uniform(0, 2 * np.pi, n)
X = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)]) + rng.normal(0, 0.25, (n, 2))
y = (radius > 1.5).astype(int)

embedding = bamboo_forest.RandomTreesEmbedding(n_estimators=50, max_depth=5).fit(X)
raw = LogisticRegression().fit(X, y)
leaves = LogisticRegression(max_iter=1000).fit(embedding.transform(X), y)

gx, gy, grid = grid2d((-3.2, -3.2), (3.2, 3.2))
codes, grid_codes = embedding.transform(X), embedding.transform(grid)
maps = {
    f"Logistic regression on x\naccuracy {raw.score(X, y):.3f}": raw.predict_proba(grid),
    f"Logistic regression on the leaves\naccuracy {leaves.score(codes, y):.3f}": (
        leaves.predict_proba(grid_codes)
    ),
}
fig, axes = panels(2, width=3.8)
for ax, (name, proba) in zip(axes, maps.items(), strict=True):
    ax.contourf(gx, gy, proba[:, 1].reshape(gx.shape), levels=np.linspace(0, 1, 11), cmap=DIVERGING)
    for label, marker in ((0, "o"), (1, "^")):
        ax.scatter(
            *X[y == label].T,
            s=12,
            c=CLASS_COLORS[label],
            marker=marker,
            edgecolors="white",
            linewidths=0.5,
        )
    ax.set_title(name)
    bare(ax)
fig.suptitle(
    f"RandomTreesEmbedding (50 trees, {embedding.transform(X).shape[1]} sparse "
    "one-hot features), fitted without labels",
    color=MUTED,
    fontsize=9,
)
save(fig, "tree_embedding")
