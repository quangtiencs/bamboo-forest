"""Monotone constraints
====================

Demand that may only fall as the price rises.
"""

import numpy as np

import bamboo_forest
from _gallery import AQUA, BLUE, DATA, MUTED, ORANGE, panels, save

rng = np.random.default_rng(0)
n = 200
price = rng.uniform(0, 10, n)
demand = 10 * np.exp(-0.25 * price) + rng.normal(0, 1.5, n)
X = price[:, None]

grid = np.linspace(0, 10, 300)
G = grid[:, None]
truth = 10 * np.exp(-0.25 * grid)
models = {
    "unconstrained": (bamboo_forest.BoostRegressor(n_estimators=300), ORANGE),
    "monotone_constraints=[-1]": (
        bamboo_forest.BoostRegressor(n_estimators=300, monotone_constraints=[-1]),
        BLUE,
    ),
}

fig, axes = panels(1, width=5.6)
ax = axes[0]
ax.scatter(price, demand, s=7, c=DATA, alpha=0.7, linewidths=0)
ax.plot(grid, truth, color=AQUA, linestyle="--", linewidth=1.5, label="true mean")
for name, (model, color) in models.items():
    pred = model.fit(X, demand).predict(G)
    rmse = np.sqrt(np.mean((pred - truth) ** 2))
    ax.plot(grid, pred, color=color, label=f"{name} (error {rmse:.2f})")
ax.set_xlabel("price")
ax.set_ylabel("demand")
ax.set_title("Demand can only fall as the price rises")
ax.legend(fontsize=8)
fig.suptitle("200 noisy points; error = RMSE against the true mean", color=MUTED, fontsize=9)
save(fig, "monotone_constraints")
