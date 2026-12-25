"""Feature effects
===============

How a booster's prediction changes with three features of a synthetic problem:
ICE curves, partial dependence, accumulated local effects and the mean target.
``f0`` acts only through its interaction with ``f1``: its partial dependence is
flat, but its ICE curves fan out. ``f2`` has an additive effect, so its curves
are parallel.
"""

import numpy as np

import bamboo_forest
from _gallery import save, style
from bamboo_forest import plotting
from bamboo_forest.inspection import partial_dependence

rng = np.random.default_rng(0)
X = rng.uniform(0, 1, size=(4000, 4))
y = 4 * X[:, 0] * (X[:, 1] - 0.5) + 2 * np.sin(3 * X[:, 2]) + 0.2 * rng.normal(size=4000)
model = bamboo_forest.BoostRegressor().fit(X, y)
effects = partial_dependence(model, X, y, features=[0, 1, 2])

style()
axes = plotting.plot_partial_dependence_grid(
    effects,
    ncols=3,
    n_ice=60,
    title="Feature effects of a BoostRegressor on y = 4 f0 (f1 - 0.5) + 2 sin(3 f2) + noise",
    figsize=(11.0, 4.4),
)
save(axes.flat[0].figure, "partial_dependence")
