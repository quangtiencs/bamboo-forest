"""SHAP values
===========

Exact SHAP values of a booster on the California housing data.
"""

import numpy as np
from sklearn.datasets import fetch_california_housing

import bamboo_forest
from _gallery import GRID, MUTED, SEQUENTIAL, panels, save

data = fetch_california_housing(as_frame=True)
X, y = data.data, data.target
model = bamboo_forest.BoostRegressor().fit(X, y)

rng = np.random.default_rng(0)
rows = rng.choice(len(X), 2000, replace=False)
phi = model.shap_values(X.iloc[rows])[:, :-1]  # last column: expected value
order = np.argsort(np.abs(phi).mean(axis=0))

fig, axes = panels(1, width=6.4, height=4.2)
ax = axes[0]
for pos, j in enumerate(order):
    values = X.iloc[rows, j].to_numpy()
    lo, hi = np.percentile(values, [5, 95])
    color = np.clip((values - lo) / (hi - lo + 1e-12), 0, 1)
    jitter = rng.normal(0, 0.12, len(rows))
    ax.scatter(
        phi[:, j], pos + jitter, c=color, cmap=SEQUENTIAL, vmin=-0.15, vmax=1, s=4, linewidths=0
    )
ax.axvline(0, color=GRID, linewidth=1, zorder=0)
ax.set_yticks(range(len(order)), [X.columns[j] for j in order])
ax.set_xlabel("SHAP value (contribution to the predicted house value, $100k)")
ax.set_title("Exact TreeSHAP values: each dot is a district")
sm = ax.figure.colorbar(ax.collections[-1], ax=ax, ticks=[-0.15, 1], fraction=0.04)
sm.ax.set_yticklabels(["low", "high"])
sm.set_label("feature value", color=MUTED)
sm.outline.set_visible(False)
fig.suptitle(
    "BoostRegressor with defaults on California housing (20 640 districts, 2 000 shown)",
    color=MUTED,
    fontsize=9,
)
save(fig, "shap_values")
