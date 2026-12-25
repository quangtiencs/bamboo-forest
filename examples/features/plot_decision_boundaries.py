"""Decision boundaries
===================

Random forest, extra trees and gradient boosting on two moons.
"""

import numpy as np

import bamboo_forest
from _gallery import CLASS_COLORS, DIVERGING, bare, grid2d, panels, save


def moons(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaved half circles with Gaussian noise."""
    t = rng.uniform(0, np.pi, n)
    y = rng.integers(0, 2, n)
    x0 = np.where(y == 0, np.cos(t), 1 - np.cos(t))
    x1 = np.where(y == 0, np.sin(t), 0.5 - np.sin(t))
    return np.column_stack([x0, x1]) + rng.normal(0, 0.2, (n, 2)), y


rng = np.random.default_rng(0)
X, y = moons(600, rng)
X_test, y_test = moons(5000, rng)
models = {
    "Random forest": bamboo_forest.RandomForestClassifier(),
    'Extra trees (splitter="random")': bamboo_forest.RandomForestClassifier(splitter="random"),
    "Gradient boosting": bamboo_forest.BoostClassifier(n_estimators=300),
}

gx, gy, grid = grid2d((-1.6, -1.2), (2.6, 1.7))
fig, axes = panels(3)
for ax, (name, model) in zip(axes, models.items(), strict=True):
    model.fit(X, y)
    proba = model.predict_proba(grid)[:, 1].reshape(gx.shape)
    ax.contourf(gx, gy, proba, levels=np.linspace(0, 1, 11), cmap=DIVERGING)
    for label in (0, 1):
        pts = X[y == label]
        marker = "o" if label == 0 else "^"
        ax.scatter(
            *pts.T,
            s=14,
            c=CLASS_COLORS[label],
            marker=marker,
            edgecolors="white",
            linewidths=0.6,
            label=f"class {label}",
        )
    ax.set_title(f"{name}\ntest accuracy {model.score(X_test, y_test):.3f}")
    bare(ax)
axes[0].legend(loc="lower left", fontsize=8)
fig.suptitle("P(class 1) on two moons (600 training points)", color="#666666", fontsize=9)
save(fig, "decision_boundaries")
