"""Prediction intervals
====================

When the noise grows with x: probabilistic regression and quantile regression forests.
"""

import numpy as np

import bamboo_forest
from _gallery import AQUA, BLUE, DATA, MUTED, ORANGE, panels, save

rng = np.random.default_rng(0)
n = 2000
x = rng.uniform(0, 4, n)
sd = 0.1 + 0.3 * x
y = np.sin(2 * x) + rng.normal(0, sd)
X = x[:, None]

grid = np.linspace(0, 4, 400)
G = grid[:, None]
true_lo, true_hi = (
    np.sin(2 * grid) - 1.645 * (0.1 + 0.3 * grid),
    np.sin(2 * grid) + 1.645 * (0.1 + 0.3 * grid),
)

models = {
    'ProbabilisticRegressor("normal")': bamboo_forest.ProbabilisticRegressor("normal"),
    "Quantile regression forest": bamboo_forest.RandomForestRegressor(
        store_leaf_targets=True, min_samples_leaf=20
    ),
}
colors = (BLUE, ORANGE)

fig, axes = panels(2, width=4.6, sharey=True)
for ax, (name, model), color in zip(axes, models.items(), colors, strict=True):
    model.fit(X, y)
    interval = model.predict_interval(G, 0.9)
    train = model.predict_interval(X, 0.9)
    inside = np.mean((train[:, 0] <= y) & (y <= train[:, 1]))
    ax.scatter(x, y, s=3, c=DATA, alpha=0.5, linewidths=0)
    ax.fill_between(
        grid,
        interval[:, 0],
        interval[:, 1],
        color=color,
        alpha=0.25,
        linewidth=0,
        label="predicted 90% interval",
    )
    ax.plot(grid, true_lo, color=AQUA, linestyle="--", linewidth=1.5, label="true 90% interval")
    ax.plot(grid, true_hi, color=AQUA, linestyle="--", linewidth=1.5)
    ax.set_title(f"{name}\ntraining coverage {inside:.1%}")
    ax.set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].legend(loc="lower left", fontsize=8)
fig.suptitle(
    "y = sin(2x) + noise with standard deviation 0.1 + 0.3x (2 000 points)", color=MUTED, fontsize=9
)
save(fig, "prediction_intervals")
