"""Abalone age from shell measurements: sparse oblique splits
==========================================================

The age of an abalone is counted from the rings of its shell, under a
microscope. Its length, diameter, height and four weights are easier to
measure, and they are strongly correlated: what tells age apart is how they
relate (a heavy shell for its size), not any one of them. An axis-aligned
split thresholds one measurement; a sparse oblique split (``oblique=True``,
Tomita et al. 2020) thresholds a random combination ``±x_i ± x_j ...`` of a
few of them, so a forest can follow such relations directly.
"""

# %%
# Data
# ----
# 4 177 abalones, seven measurements and the sex (male, female, infant); the
# target is the number of rings.
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import KFold, cross_val_score

import bamboo_forest

abalone = fetch_openml("abalone", version=1, as_frame=True)
X, y = abalone.data, abalone.target.astype(float).to_numpy()
X.corr(numeric_only=True).round(2)

# %%
# Axis-aligned and oblique forests
# --------------------------------
# Three forests of 100 trees, scored by R² on the same ten folds. Oblique
# splits read a feature's value in a direction as its scaled bin index by
# default (``oblique_space="bin"``: scale-free), or as the value divided by its
# standard deviation (``"standardized"``). Categorical features (the sex) keep
# axis-aligned splits.
variants = {
    "axis-aligned": {},
    "oblique (bin)": {"oblique": True},
    "oblique (standardized)": {"oblique": True, "oblique_space": "standardized"},
}
cv = KFold(10, shuffle=True, random_state=0)
scores = {
    name: cross_val_score(
        bamboo_forest.RandomForestRegressor(n_estimators=100, **params), X, y, cv=cv
    )
    for name, params in variants.items()
}
for name, r2 in scores.items():
    gain = r2 - scores["axis-aligned"]
    print(
        f"{name:>22}: R² {r2.mean():.3f}, gain {gain.mean():+.3f}, "
        f"better on {np.sum(gain > 0)}/10 folds"
    )

# %%
# The folds vary more than the gain, so compare them in pairs: each line joins
# the scores of one fold.
fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
names = list(scores)
values = np.array([scores[n] for n in names])
for fold in values.T:
    ax.plot(range(len(names)), fold, "-", color="#cccccc", zorder=1)
ax.scatter(np.repeat(range(len(names)), 10), values.ravel(), s=14, color="#257de0", zorder=2)
ax.plot(range(len(names)), values.mean(axis=1), "D", color="#f47230", ms=8, label="mean", zorder=3)
ax.set(xticks=range(len(names)), xticklabels=names, ylabel="R² (one dot per fold)")
ax.set_title("Ten folds, random forests of 100 trees")
ax.legend(frameon=False)
plt.show()

# %%
# The gain is small but consistent. Oblique splits cost about 1.6 times the fit
# time of a forest here; they help most when the signal lies in combinations
# of correlated or individually weak features, and rarely hurt otherwise (see
# the benchmark in the documentation of trees).
