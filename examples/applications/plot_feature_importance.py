"""Which features matter? MDI, permutation importance and SHAP
===========================================================

Three answers to the same question about a booster that predicts California
house prices: the split gains stored in its trees (mean decrease in
impurity), the score it loses when a column is shuffled (permutation
importance), and every feature's contribution to every prediction (SHAP
values). A column of pure noise is added to the data to see which measure is
fooled. :mod:`bamboo_forest.importance` computes the three, and
:mod:`bamboo_forest.plotting` draws them.
"""

# %%
# A booster with a random column
# ------------------------------
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

import bamboo_forest
from bamboo_forest import importance, plotting

X, y = fetch_california_housing(return_X_y=True, as_frame=True)
X["random"] = np.random.default_rng(0).random(len(X))
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
model = bamboo_forest.BoostRegressor().fit(X_train, y_train)
print(f"held-out R² = {model.score(X_test, y_test):.3f}")

# %%
# Split gains against held-out permutations
# -----------------------------------------
# MDI reads the training gains of the splits. Permutation importance shuffles
# each column of the *test* set and measures the drop of R². Each method is
# scaled so that its most important feature is 1.
gains = importance.mdi(model)
held_out = importance.permutation(model, X_test, y_test, n_repeats=10)
plotting.plot_importance_comparison([held_out, gains], figsize=(7.5, 5.5))
plt.show()

# %%
# The random column receives 4% of the split gains, more than half the share
# of the median income, because on the training rows some splits on noise do
# reduce the loss. Shuffling it on new rows costs nothing. The two measures
# also disagree on the real features: the median income has 12% of the gains
# but costs 0.40 of R² when shuffled.
for name in ["random", "Latitude", "MedInc"]:
    g = gains.importances_mean[list(gains.feature_names).index(name)]
    p = held_out.importances_mean[list(held_out.feature_names).index(name)]
    print(f"{name:>9}: {100 * g:4.1f}% of the split gains, R² drop {p:+.4f} when permuted")

# %%
# Training rows overstate what the model needs
# --------------------------------------------
# On the training rows, shuffling the random column does lower the score: the
# booster memorised some noise. Held-out rows tell the honest story. The box
# plots show the ten repeats of each column: narrow boxes, stable estimates.
on_train = importance.permutation(model, X_train, y_train, n_repeats=10)
j = list(on_train.feature_names).index("random")
print(
    f"random column: R² drop {on_train.importances_mean[j]:+.4f} on the training rows, "
    f"{held_out.importances_mean[j]:+.4f} on held-out rows"
)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
plotting.plot_permutation(on_train, ax=axes[0], title="Permutation on the training rows")
plotting.plot_permutation(held_out, ax=axes[1], title="Permutation on held-out rows")
plt.show()

# %%
# Correlated columns: permute them together
# -----------------------------------------
# Shuffled alone, a latitude is paired with another district's longitude:
# often a point in the ocean, where the model extrapolates, so the drop of
# 1.41 measures the model off the data as much as the information of the
# column (Hooker, Mentch & Zhou 2021, *Unrestricted permutation forces
# extrapolation*). Shuffled together, the pair moves each district to another
# real place, and the drop is the importance of the location as a whole.
# Average rooms and bedrooms (correlation 0.85) cost as much together as the
# rooms alone: the bedrooms add nothing the rooms do not carry.
grouped = importance.permutation(
    model,
    X_test,
    y_test,
    columns={
        "location": ["Latitude", "Longitude"],
        "rooms": ["AveRooms", "AveBedrms"],
        "MedInc": ["MedInc"],
        "AveOccup": ["AveOccup"],
    },
    n_repeats=10,
)
plotting.plot_importance(grouped, figsize=(7, 3))
plt.show()

# %%
# SHAP values: direction and interactions
# ---------------------------------------
# SHAP values split every prediction into the contributions of the features.
# The beeswarm shows for each feature how its values move the predicted price
# (red: high values of the feature).
explanation = importance.shap(model, X_test.iloc[:2000], interactions=True)
plotting.plot_shap_summary(explanation, figsize=(8, 5))
plt.show()

# %%
# The dependence plot of the median income is the shape of its effect; the
# colour is the feature it interacts with most (from the interaction values),
# and the heat map shows every pair's mean interaction.
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
plotting.plot_shap_dependence(explanation, "MedInc", ax=axes[0])
plotting.plot_shap_interactions(explanation, top=6, ax=axes[1])
plt.show()

# %%
# One district's prediction, from the average price to its own:
plotting.plot_shap_waterfall(explanation, row=0, top=6, figsize=(8, 4))
plt.show()
