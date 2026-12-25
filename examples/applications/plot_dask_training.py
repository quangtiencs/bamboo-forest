"""Training on a Dask cluster
==========================

When the rows do not fit on one machine, :func:`bamboo_forest.dask.fit` trains
on the partitions where Dask holds them. Every Dask worker becomes a worker of
the fit: it bins its own rows, and the workers sum their exact histograms
over a ring of TCP connections, so no approximation is made and the rows never
move. This example runs a local cluster of four workers on the California
housing data; the same code runs on a real cluster given its scheduler
address (``Client("scheduler:8786")``).
"""

# %%
# A local cluster and a Dask DataFrame
# ------------------------------------
import dask.dataframe as dd
import matplotlib.pyplot as plt
import numpy as np
from distributed import Client, LocalCluster
from sklearn.datasets import fetch_california_housing

import bamboo_forest
from bamboo_forest import dask as bf_dask

X, y = fetch_california_housing(return_X_y=True, as_frame=True)
features = list(X.columns)
cluster = LocalCluster(n_workers=4, threads_per_worker=1, processes=False, dashboard_address=None)
client = Client(cluster)
frame = dd.from_pandas(X.assign(price=y), npartitions=8).persist()
print(f"{frame.npartitions} partitions on {len(client.scheduler_info()['workers'])} workers")

# %%
# The same model as on one machine
# --------------------------------
# Without row sampling, the distributed booster is the one a single machine
# grows from all the rows, up to the order of floating-point sums. Boosting
# samples 80% of the rows per tree by default (``subsample=0.8``); a
# distributed fit draws each row from its number and the seed, not from one
# generator in row order, so the sampled model matches the standalone one
# statistically rather than tree by tree.
fits = {}
for name, params in [("subsample=1.0", {"subsample": 1.0}), ("default (subsample=0.8)", {})]:
    distributed = bf_dask.fit(
        bamboo_forest.BoostRegressor(n_estimators=200, **params), frame[features], frame["price"]
    )
    standalone = bamboo_forest.BoostRegressor(n_estimators=200, **params).fit(X, y)
    fits[name] = (standalone.predict(X), distributed.predict(X))
    print(
        f"{name:>24}: R² {standalone.score(X, y):.4f} on one machine, "
        f"{distributed.score(X, y):.4f} distributed, "
        f"largest difference {np.max(np.abs(fits[name][0] - fits[name][1])):.1e}"
    )

# %%
# Predictions can also stay on the cluster: :func:`bamboo_forest.dask.predict`
# returns a Dask array computed partition by partition.
lazy = bf_dask.predict(distributed, frame[features])
print(type(lazy).__name__, lazy.blocks[0].compute()[:3])

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
for ax, (name, (single, dist)) in zip(axes, fits.items(), strict=True):
    ax.scatter(single, dist, s=2, alpha=0.3, color="#257de0")
    ax.plot([0, 5.5], [0, 5.5], color="#999999", lw=0.8)
    ax.set(title=name, xlabel="prediction, one machine")
axes[0].set_ylabel("prediction, four Dask workers")
plt.show()

# %%
# Forests send one histogram per node to the other workers: on large data,
# bound their depth (``max_depth``) or leaf size (``min_samples_leaf``) rather
# than growing every tree to single rows. Spark and Ray have the same entry
# points (:mod:`bamboo_forest.spark`, :mod:`bamboo_forest.ray`).
client.close()
cluster.close()
