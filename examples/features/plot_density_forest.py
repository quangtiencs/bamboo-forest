"""Density forests
===============

Density estimation on a banana-shaped sample: one tree against a forest.
"""

import numpy as np

import bamboo_forest
from _gallery import DATA, MUTED, SEQUENTIAL, bare, grid2d, panels, save


def banana(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw `n` points of a curved, non-Gaussian 2-D density."""
    u = rng.normal(0, 1.0, n)
    return np.column_stack([u, 0.5 * u**2 - 1 + rng.normal(0, 0.3, n)])


rng = np.random.default_rng(0)
X, X_test = banana(3000, rng), banana(5000, rng)
models = {
    "One tree, pruned by 5-fold CV": bamboo_forest.DensityForest(
        n_estimators=1, sample_fraction=1.0, max_leaf_size=10, cv_folds=5
    ),
    "DensityForest (100 trees)": bamboo_forest.DensityForest(),
    "DensityForest, linear leaves": bamboo_forest.DensityForest(leaf_model="linear"),
}
gx, gy, grid = grid2d((-3.2, -2.2), (3.2, 4.0))
cap = 0.3  # common color scale; the few higher peaks saturate
fig, axes = panels(3)
for ax, (name, model) in zip(axes, models.items(), strict=True):
    model.fit(X)
    dens = model.density(grid).reshape(gx.shape)
    ax.contourf(gx, gy, np.minimum(dens, cap), levels=np.linspace(0, cap, 15), cmap=SEQUENTIAL)
    ax.scatter(*X[:300].T, s=2, c=DATA, linewidths=0, alpha=0.6)
    loglik = np.mean(model.score_samples(X_test))
    ax.set_title(f"{name}\nheld-out mean log-likelihood {loglik:.3f}")
    ax.set_xlim(gx.min(), gx.max())
    ax.set_ylim(gy.min(), gy.max())
    bare(ax)
fig.suptitle(
    "Estimated density of 3 000 points (300 shown); higher log-likelihood is better",
    color=MUTED,
    fontsize=9,
)
save(fig, "density_forest")
