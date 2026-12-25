"""How does each feature act? Partial dependence, ICE and ALE
==========================================================

Importances say which features a model uses, not how. For a booster that
predicts California house prices, :func:`bamboo_forest.inspection.partial_dependence`
varies each input column over a grid and records the prediction of every
row (ICE curves), their mean (partial dependence), the effect measured only
near the data (accumulated local effects), and the mean prediction and mean
price of the districts near each value. The census income data then adds
categories and missing values.

The same effects are drawn twice: as an interactive view (search, toggles,
tooltips) and as matplotlib figures.
"""

# %%
# A booster and its feature effects
# ---------------------------------
# Effects are computed on held-out districts, so the mean prices compare
# with the predictions; 2000 of them are sampled.
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

import bamboo_forest
from bamboo_forest import inspection, plotting

X, y = fetch_california_housing(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
model = bamboo_forest.BoostRegressor().fit(X_train, y_train)
effects = inspection.partial_dependence(model, X_test, y_test)

# %%
# Explore every feature
# ---------------------
# In a notebook the result displays an interactive view: search and pick
# features on the left, switch curves on and off, centre them, compare
# panels on one scale and hover for the values. ``effects.to_html(path)``
# writes the same view to a page that opens in any browser, offline.
effects

# %%
# Six features at a glance
# ------------------------
# Panels are ordered by how much their partial dependence varies and share
# one vertical scale (price in $100 000), so the size of the effects
# compares. Below each panel, the histogram tells where the data are.
plotting.plot_partial_dependence_grid(effects, top=6)
plt.show()

# %%
# The median income raises the price steadily, for every district alike: the
# grey ICE curves are parallel. Location dominates, and there the curves
# disagree.

# %%
# Latitude: where the curves part
# -------------------------------
lat = effects["Latitude"]
print(f"latitude: range {lat.effect_range():.2f}, ICE spread {lat.heterogeneity():.2f}")
print(f"median income: ICE spread {effects['MedInc'].heterogeneity():.2f}")
plotting.plot_partial_dependence(effects, "Latitude", figsize=(8, 5.5))
plt.show()

# %%
# Three curves tell three different stories:
#
# * **partial dependence** (blue) sets every district's latitude to each
#   value and keeps its longitude: a district of Los Angeles moved to the
#   latitude of San Francisco lands in the Pacific or the desert, rows that
#   do not exist and where the trees extrapolate;
# * **accumulated local effects** (dash-dotted) only move districts a little,
#   within the latitudes near their own: they fall further north of 38°,
#   where partial dependence was propped up by districts moved there from the
#   coast;
# * the **mean prices** (dots) and **mean predictions** (dashed) of the
#   districts near each latitude climb around 37.5°: the Bay Area. That is
#   longitude and income at work, not latitude, so neither effect curve shows
#   it.
#
# Latitude and longitude act together: their ICE curves spread far more than
# those of the median income.

# %%
# Centred ICE curves: interactions
# --------------------------------
# Starting every curve at zero (``centered=True``) leaves only their shapes.
# Crowding means a uniform effect; fanning out, an interaction with other
# features.
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
plotting.plot_partial_dependence(effects, "MedInc", centered=True, ax=axes[0])
plotting.plot_partial_dependence(effects, "AveOccup", centered=True, ax=axes[1])
plt.show()

# %%
# Across the grid of occupancies, the price falls by $210 000 or more in 5%
# of the districts and by $2 000 or less in another 5%: occupancy interacts
# with other features. The median income adds between $145 000 and $262 000
# to 90% of the districts.

# %%
# Categories and missing values
# -----------------------------
# The census income data has categorical features and missing values (the
# occupation and work class of some people). For a classifier the
# prediction is the probability of the positive class, and the dots are the
# share of people earning more than $50k.
from sklearn.datasets import fetch_openml

adult = fetch_openml("adult", version=2, as_frame=True)
Xa = adult.data.drop(columns=["fnlwgt", "education-num"])
ya = adult.target.astype(str).to_numpy()
Xa_train, Xa_test, ya_train, ya_test = train_test_split(Xa, ya, test_size=0.25, random_state=0)
clf = bamboo_forest.BoostClassifier().fit(Xa_train, ya_train)
income = inspection.partial_dependence(
    clf,
    Xa_test,
    ya_test,
    features=["age", "occupation", "hours-per-week", "marital-status"],
)
plotting.plot_partial_dependence_grid(income, ncols=2, figsize=(13, 10))
plt.show()

# %%
# Diamonds are the partial dependence of each category, bars the middle 80%
# of the ICE values, dashes the mean prediction of the people in the category
# and dots their observed share. The probability of married people is far
# above the partial dependence of marriage: they are also older (43 years on
# average, against 35) and work longer weeks (43 hours, against 38), which
# the effect of the category alone leaves out.
#
# The panel on the right of ``occupation`` is a missing occupation (6% of the
# people, nearly all with a missing work class too). The model treats it like
# the lower-paid occupations (partial dependence 0.17, against 0.15 for
# farming and other services), and only 9% of these people earn more than
# $50k.
