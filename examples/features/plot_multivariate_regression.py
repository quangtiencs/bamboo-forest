"""Correlated outputs
==================

A bivariate normal whose correlation and scales depend on x.
"""

import numpy as np

import bamboo_forest
from _gallery import AQUA, BLUE, DATA, MUTED, panels, save

rng = np.random.default_rng(0)
n = 4000
x = rng.uniform(-1, 1, n)
rho = 0.8 * x  # correlation from -0.8 to 0.8
s1, s2 = 1.0 + 0.5 * (x + 1), 1.0 - 0.3 * x
z1, z2 = rng.normal(size=(2, n))
y = np.column_stack([s1 * z1, s2 * (rho * z1 + np.sqrt(1 - rho**2) * z2)])

model = bamboo_forest.ProbabilisticRegressor("multivariate_normal").fit(x[:, None], y)


def ellipse(mean: np.ndarray, cov: np.ndarray, level: float = 4.605) -> np.ndarray:
    """Boundary of the 90% region of a bivariate normal (chi-square quantile 4.605)."""
    vals, vecs = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, 200)
    circle = np.stack([np.cos(t), np.sin(t)])
    return (mean[:, None] + vecs @ (np.sqrt(level * vals)[:, None] * circle)).T


fig, axes = panels(3, sharex=True, sharey=True)
for ax, x0 in zip(axes, (-0.8, 0.0, 0.8), strict=True):
    near = np.abs(x - x0) < 0.08
    ax.scatter(*y[near].T, s=5, c=DATA, alpha=0.7, linewidths=0)
    r, a, b = 0.8 * x0, 1.0 + 0.5 * (x0 + 1), 1.0 - 0.3 * x0
    true_cov = np.array([[a * a, r * a * b], [r * a * b, b * b]])
    pred_mean = model.predict(np.array([[x0]]))[0]
    pred_cov = model.predict_covariance(np.array([[x0]]))[0]
    ax.plot(
        *ellipse(np.zeros(2), true_cov).T,
        color=AQUA,
        linestyle="--",
        linewidth=1.5,
        label="true 90% region",
    )
    ax.plot(*ellipse(pred_mean, pred_cov).T, color=BLUE, label="predicted 90% region")
    corr = pred_cov[0, 1] / np.sqrt(pred_cov[0, 0] * pred_cov[1, 1])
    ax.set_title(f"x = {x0:+.1f}: correlation {corr:+.2f} (true {r:+.2f})")
    ax.set_xlabel("y1")
    ax.set_aspect("equal")
axes[0].set_ylabel("y2")
axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle(
    'ProbabilisticRegressor("multivariate_normal") on 4 000 rows; points with x '
    "within 0.08 of each slice",
    color=MUTED,
    fontsize=9,
)
save(fig, "multivariate_regression")
