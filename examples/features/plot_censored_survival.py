"""Right-censored durations
========================

The censored likelihood against two naive fits.
"""

import numpy as np

import bamboo_forest
from _gallery import AQUA, BLUE, DATA, MUTED, ORANGE, panels, save

rng = np.random.default_rng(0)
n = 3000
x = rng.uniform(0, 1, n)
scale = np.exp(1.0 + 1.5 * x)  # Weibull scale grows with x
event = scale * rng.weibull(1.5, n)
follow_up = rng.exponential(6.0, n)
y = np.minimum(event, follow_up)
censored = event > follow_up
X = x[:, None]

grid = np.linspace(0, 1, 200)
G = grid[:, None]
true_median = np.exp(1.0 + 1.5 * grid) * np.log(2) ** (1 / 1.5)


def fit(X: np.ndarray, y: np.ndarray, censored: np.ndarray | None = None) -> np.ndarray:
    """Predicted median duration of a Weibull model on the grid."""
    model = bamboo_forest.ProbabilisticRegressor("weibull").fit(X, y, censored=censored)
    return model.predict_quantiles(G, 0.5)


fig, axes = panels(1, width=5.2)
ax = axes[0]
ax.scatter(x[~censored], y[~censored], s=5, c=DATA, alpha=0.5, linewidths=0, label="event")
ax.scatter(
    x[censored],
    y[censored],
    s=8,
    c="none",
    edgecolors=DATA,
    linewidths=0.5,
    alpha=0.7,
    marker="^",
    label="censored (still running)",
)
ax.plot(grid, true_median, color=AQUA, linestyle="--", linewidth=1.5, label="true median")
ax.plot(grid, fit(X, y, censored), color=BLUE, label="censored likelihood")
ax.plot(grid, fit(X[~censored], y[~censored]), color=ORANGE, label="censored rows dropped")
ax.set_ylim(0, 25)
ax.set_xlabel("x")
ax.set_ylabel("duration")
ax.set_title(f"Survival times, {censored.mean():.0%} right-censored")
ax.legend(fontsize=8, loc="upper left")
fig.suptitle(
    "Weibull durations whose scale grows with x, cut by an exponential follow-up",
    color=MUTED,
    fontsize=9,
)
save(fig, "censored_survival")
