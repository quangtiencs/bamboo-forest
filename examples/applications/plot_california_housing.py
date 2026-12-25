"""California house prices: geographic features and prediction intervals
=====================================================================

The median house value of a California block group depends on where it is:
near the coast, near a large city. Latitude and longitude alone let trees learn
that slowly, one rectangle at a time. *Geographic features* compute, inside the
model, the distance to reference geometries (here the Pacific coastline and the
largest cities), so a loaded model still predicts from raw coordinates.

The second half asks how sure the model is: 90% prediction intervals from a
probabilistic regressor and from a quantile regression forest, and how often
they hold the true price.
"""

# %%
# Data
# ----
# 20 640 block groups of the 1990 census; the target is the median house value
# in units of $100 000 (capped at 5).
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

import bamboo_forest

data = fetch_california_housing(as_frame=True)
X, y = data.data, data.target.to_numpy()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
X.head()

# %%
# Reference layers
# ----------------
# A coarse Pacific coastline (a line through 18 coastal points, north to south)
# and the six largest cities, as WKT. Coordinates are longitude then latitude.
COAST = [
    (-124.20, 41.76), (-124.16, 40.80), (-123.80, 39.45), (-122.99, 38.00),
    (-122.51, 37.77), (-122.03, 36.96), (-121.90, 36.60), (-121.80, 36.27),
    (-120.88, 35.37), (-120.47, 34.45), (-119.70, 34.40), (-118.78, 34.03),
    (-118.50, 34.01), (-118.19, 33.77), (-117.93, 33.61), (-117.38, 33.20),
    (-117.25, 32.75), (-117.12, 32.53),
]  # fmt: skip
CITIES = {
    "Los Angeles": (-118.24, 34.05),
    "San Diego": (-117.16, 32.72),
    "San Jose": (-121.89, 37.34),
    "San Francisco": (-122.42, 37.77),
    "Fresno": (-119.79, 36.74),
    "Sacramento": (-121.49, 38.58),
}
layers = {
    "layers": [
        {
            "name": "coast",
            "calcer": "distance",
            "geometries": ["LINESTRING (" + ", ".join(f"{x} {y}" for x, y in COAST) + ")"],
        },
        {
            "name": "city",
            "calcer": ["nearest", "distance"],
            "ids": list(CITIES),
            "geometries": [f"POINT ({x} {y})" for x, y in CITIES.values()],
        },
    ]
}

# %%
# Coordinates alone against coordinates plus layers
# -------------------------------------------------
# The same booster (default parameters), with and without the layers. The
# layers add three features per row: the distance to the coast, the nearest
# city (categorical) and the distance to it, in metres.
plain = bamboo_forest.BoostRegressor().fit(X_train, y_train)
geo = bamboo_forest.BoostRegressor(
    geo_features={"home": ("Latitude", "Longitude")}, geo_processing=layers
).fit(X_train, y_train)
scores = {
    "coordinates": plain.score(X_test, y_test),
    "+ coast and cities": geo.score(X_test, y_test),
}
for name, r2 in scores.items():
    print(f"{name:>20}: R² = {r2:.3f}")

# %%
# The map shows the price of every block group and the two layers; the bars
# compare the held-out R².
fig, (ax_map, ax_bar) = plt.subplots(
    1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1.2, 1]}, layout="constrained"
)
pts = ax_map.scatter(X["Longitude"], X["Latitude"], c=y, s=1, cmap="viridis", alpha=0.6)
ax_map.plot(*zip(*COAST, strict=True), color="#f47230", lw=2, label="coastline")
for name, (lng, lat) in CITIES.items():
    ax_map.plot(lng, lat, "o", color="black", ms=4)
    ax_map.annotate(name, (lng, lat), xytext=(4, 3), textcoords="offset points", fontsize=8)
ax_map.set(xlabel="longitude", ylabel="latitude", title="Median house value ($100k)")
ax_map.set_aspect("equal")
ax_map.legend(loc="upper right", frameon=False)
fig.colorbar(pts, ax=ax_map, shrink=0.8)
ax_bar.barh(list(scores), list(scores.values()), color=["#9c9c9c", "#257de0"])
for i, r2 in enumerate(scores.values()):
    ax_bar.text(r2 - 0.01, i, f"{r2:.3f}", va="center", ha="right", color="white")
ax_bar.set(xlim=(0.6, 0.9), xlabel="held-out R²", title="Boosting, default parameters")
plt.show()

# %%
# New places
# ----------
# A random split puts every test block group next to training ones, so even
# coordinates alone interpolate well. A model is also used where it has seen
# no data: hold out whole 1° squares of latitude and longitude (spatial block
# cross-validation), so that each fold predicts regions absent from training.
from sklearn.model_selection import GroupKFold

blocks = np.floor(X["Latitude"]) * 1000 + np.floor(X["Longitude"])
spatial = {name: [] for name in scores}
for train, test in GroupKFold(5).split(X, y, blocks):
    for name, model in [
        ("coordinates", bamboo_forest.BoostRegressor()),
        (
            "+ coast and cities",
            bamboo_forest.BoostRegressor(
                geo_features={"home": ("Latitude", "Longitude")}, geo_processing=layers
            ),
        ),
    ]:
        model.fit(X.iloc[train], y[train])
        spatial[name].append(model.score(X.iloc[test], y[test]))
for name, r2 in spatial.items():
    print(f"{name:>20}: R² = {np.mean(r2):.3f} on new regions, by fold {np.round(r2, 3)}")

# %%
# Every score drops on new regions. On average the layers help there at
# least as much as on the random split (+0.019 against +0.012): the distance
# to the coast and to the cities carries over to places without training
# data, while the effect of the coordinates has to be learned region by
# region. The folds vary widely, though: +0.16 in one, -0.17 in another.
# Predicting a region without data stays uncertain, with or without the
# layers; random splits hide this, so evaluate geographic models by regions.

# %%
# Prediction intervals
# --------------------
# A probabilistic regressor predicts a full distribution of the price (here a
# log-normal: prices are positive and skewed); a quantile regression forest
# keeps the training targets of its leaves and reads quantiles from them. Both
# give 90% intervals; on held-out rows, about 90% of the true prices should
# fall inside.
models = {
    "ProbabilisticRegressor\n(log-normal)": bamboo_forest.ProbabilisticRegressor("lognormal"),
    "Quantile regression\nforest": bamboo_forest.RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, store_leaf_targets=True
    ),
}
intervals = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    lo, hi = model.predict_interval(X_test, coverage=0.9).T
    intervals[name] = (lo, hi)
    inside = np.mean((lo <= y_test) & (y_test <= hi))
    print(
        f"{name.replace(chr(10), ' '):>40}: "
        f"coverage {inside:.3f}, mean width {np.mean(hi - lo):.2f}"
    )

# %%
# The log-normal intervals are a little too narrow (coverage under 0.9): the
# prices capped at 5 are not log-normal. The forest's are wider than needed,
# since its leaves of a few block groups hold few prices to read quantiles from.
#
# 60 held-out block groups, sorted by price: the intervals widen where prices
# are hard to predict, and the forest's intervals stop at the cap of 5 (it
# only returns observed prices).
rng = np.random.default_rng(0)
idx = rng.choice(len(y_test), 60, replace=False)
idx = idx[np.argsort(y_test[idx])]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
for ax, (name, (lo, hi)), color in zip(
    axes, intervals.items(), ["#257de0", "#f47230"], strict=True
):
    pos = np.arange(len(idx))
    ax.vlines(pos, lo[idx], hi[idx], color=color, lw=3, alpha=0.5, label="90% interval")
    ax.plot(pos, y_test[idx], "k.", label="true value")
    ax.set(title=name.replace("\n", " "), xlabel="held-out block groups, by price", xticks=[])
axes[0].set_ylabel("median house value ($100k)")
axes[0].legend(frameon=False, loc="upper left")
plt.show()
