"""Where Californians live: density forests on a map
=================================================

The block groups of the California housing data sit where people live: along
the coast, around the bay and in the Central Valley. A density forest estimates
that density from the coordinates alone. Its trees cut the map into boxes, but
the coast runs diagonally; with ``rotation=True`` each tree cuts the map along
directions of its own, and the forest averages them.
"""

# %%
# Data
# ----
# The longitude and latitude of 20 640 block groups, three quarters to fit and
# a quarter to measure the held-out log-likelihood.
#
# The coordinates are rounded to 0.01°, so the points sit on a lattice and
# thousands share their coordinates with another point. A density on such data
# is a sum of point masses, and an estimator can win log-likelihood by
# squeezing boxes around lattice points rather than by learning the map (a
# rotation that happens to align with the lattice makes very thin boxes). As
# usual for rounded data, we spread each point uniformly over its rounding cell
# (*dequantization*), which leaves the map unchanged at any visible scale.
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

import bamboo_forest

coords = fetch_california_housing(as_frame=True).data[["Longitude", "Latitude"]].to_numpy()
coords = coords + np.random.default_rng(0).uniform(-0.005, 0.005, coords.shape)
train, test = train_test_split(coords, test_size=0.25, random_state=0)

# %%
# Axis-aligned boxes against rotated ones
# ---------------------------------------
# A rotated tree is grown on the standardized coordinates turned by a random
# rotation; its leaves are still boxes there, so their volumes, and the
# density, stay exact. The forest averages trees cut along many directions,
# which follows the diagonal coast and valleys better than boxes aligned with
# the meridians.
n_trees = [10, 30, 100, 300]
scores = {"axis-aligned": [], "rotation=True": []}
for n in n_trees:
    for name, rotation in [("axis-aligned", False), ("rotation=True", True)]:
        model = bamboo_forest.DensityForest(n_estimators=n, rotation=rotation).fit(train)
        scores[name].append(model.score_samples(test).mean())
for name, values in scores.items():
    print(f"{name:>14}: " + ", ".join(f"{v:.3f}" for v in values))

# %%
# The maps show the log-density of the two forests of 100 trees.
models = {
    name: bamboo_forest.DensityForest(n_estimators=100, rotation=rotation).fit(train)
    for name, rotation in [("axis-aligned", False), ("rotation=True", True)]
}
gx, gy = np.meshgrid(np.linspace(-124.6, -114, 320), np.linspace(32.4, 42.1, 300))
grid = np.column_stack([gx.ravel(), gy.ravel()])

fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), layout="constrained")
for ax, (name, model) in zip(axes[:2], models.items(), strict=True):
    log_density = model.score_samples(grid).reshape(gx.shape)
    image = ax.pcolormesh(
        gx, gy, np.clip(log_density, -6, None), cmap="magma", shading="auto", rasterized=True
    )
    ax.set(title=f"{name}, 100 trees", xlabel="longitude", xticks=[], yticks=[])
    ax.set_aspect("equal")
axes[0].set_ylabel("latitude")
fig.colorbar(image, ax=axes[:2], shrink=0.8, label="log-density")
for (name, values), color in zip(scores.items(), ["#9c9c9c", "#257de0"], strict=True):
    axes[2].plot(n_trees, values, "o-", color=color, label=name)
axes[2].set(
    xscale="log",
    xlabel="number of trees",
    ylabel="held-out mean log-likelihood",
    title="Higher is better",
)
axes[2].legend(frameon=False)
plt.show()

# %%
# Rotations suit continuous, correlated features such as coordinates. On
# features with point masses or sharp axis-aligned edges (counts, integers,
# bounded measurements) axis-aligned boxes do better, which is why
# ``rotation`` is off by default; see the benchmark in the documentation of
# unsupervised models.
