"""Who earns more than $50k? Categorical features and SHAP values
==============================================================

The adult census data (48 842 people) mixes numbers (age, hours per week,
capital gains) with categories (occupation, education, marital status). A
booster reads the pandas categories as they are, with no one-hot or label
encoding. Exact TreeSHAP values then split every prediction into one
contribution per feature: which features matter overall, how a feature's
effect changes with its value, and why one person got their score.
"""

# %%
# Data
# ----
# ``fetch_openml`` returns the categorical columns as pandas categories, which
# Bamboo Forest detects (``categorical_features="auto"``).
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

import bamboo_forest

adult = fetch_openml("adult", version=2, as_frame=True)
X = adult.data.drop(columns=["fnlwgt", "education-num"])  # a weight and a copy of education
y = (adult.target == ">50K").to_numpy().astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)
X.dtypes

# %%
# A booster with default parameters
# ---------------------------------
model = bamboo_forest.BoostClassifier().fit(X_train, y_train)
print(f"held-out AUC: {roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]):.3f}")

# %%
# SHAP values
# -----------
# :func:`bamboo_forest.importance.shap` returns the SHAP values with the
# feature values they explain and their unit: for a binary classifier, the
# log-odds of the positive class. Each row adds up to that row's log-odds.
from bamboo_forest import importance, plotting

sample = X_test.iloc[:2000]
explanation = importance.shap(model, sample)
proba = model.predict_proba(sample)[:, 1]
log_odds = np.log(proba / (1 - proba))
total = explanation.values.sum(axis=1) + explanation.base_values
print(f"unit: {explanation.metadata['output_label']}")
print(f"rows sum to the log-odds: {np.allclose(total, log_odds)}")

# %%
# The beeswarm shows every person's contribution of every feature (colour:
# the value of a numerical feature, high in red; categories have no order and
# stay grey); the dependence plot shows the contribution of age against age,
# one colour per sex.
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
plotting.plot_shap_summary(explanation, top=10, ax=axes[0])
plotting.plot_shap_dependence(explanation, "age", color_by="sex", ax=axes[1])
plt.show()

# %%
# Marital status and age lead, then relationship, capital gains and
# education. Age lowers the odds sharply below 25 and raises them most between
# 45 and 55, a little less after; the vertical spread at a given age is its
# interaction with the other features.

# %%
# Why one person got their score
# ------------------------------
# The waterfall starts from the expected log-odds over the training data and
# adds the contributions of one person's features, largest first, up to their
# own log-odds: here a person the model gives about a 70% chance.
person = int(np.argmin(np.abs(proba - 0.7)))
print(f"P(>50k) = {proba[person]:.2f}")
plotting.plot_shap_waterfall(explanation, row=person, top=8, figsize=(8, 4.5))
plt.show()

# %%
# A master's degree, marriage and a 50-hour week raise this person's odds
# most; having no capital gains lowers them a little.
