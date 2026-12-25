"""Interaction constraints
=======================

An additive model fills in a region it never saw.
"""

import numpy as np
from matplotlib.patches import Rectangle

import bamboo_forest
from _gallery import DIVERGING, MUTED, bare, grid2d, panels, save


def truth(p: np.ndarray) -> np.ndarray:
    """Return an additive surface: no interaction between the two features."""
    return np.sin(2 * p[:, 0]) + np.cos(2 * p[:, 1])


rng = np.random.default_rng(0)
X = rng.uniform(-2, 2, (1500, 2))
X = X[~((X[:, 0] > 0) & (X[:, 1] > 0))]  # no training data in the top-right quadrant
y = truth(X) + rng.normal(0, 0.3, len(X))

gx, gy, grid = grid2d((-2, -2), (2, 2), 160)
hole = (grid[:, 0] > 0) & (grid[:, 1] > 0)
models = {
    "Unconstrained": bamboo_forest.BoostRegressor(),
    "interaction_constraints=[[0], [1]]": bamboo_forest.BoostRegressor(
        interaction_constraints=[[0], [1]]
    ),
}
surfaces = {"True surface sin(2 x0) + cos(2 x1)": truth(grid)}
for name, model in models.items():
    pred = model.fit(X, y).predict(grid)
    rmse = np.sqrt(np.mean((pred[hole] - truth(grid)[hole]) ** 2))
    surfaces[f"{name}\nerror in the empty quadrant {rmse:.2f}"] = pred

fig, axes = panels(3)
for ax, (name, z) in zip(axes, surfaces.items(), strict=True):
    ax.contourf(
        gx,
        gy,
        z.reshape(gx.shape),
        levels=np.linspace(-2.2, 2.2, 12),
        cmap=DIVERGING,
        extend="both",
    )
    ax.add_patch(Rectangle((0, 0), 2, 2, fill=False, edgecolor=MUTED, linewidth=1, ls="--"))
    ax.set_title(name)
    bare(ax)
fig.suptitle(
    f"{len(X)} noisy points, none in the dashed quadrant; trees that split on one "
    "feature each keep the fit additive, so it extends there (error = RMSE)",
    color=MUTED,
    fontsize=9,
)
save(fig, "interaction_constraints")
