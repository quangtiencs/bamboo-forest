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
# ``shap_values`` returns one column per feature plus the expected value; for a
# classifier they explain the log-odds. Each row sums to that row's log-odds.
sample = X_test.iloc[:2000]
shap = model.shap_values(sample)
contributions, base = shap[:, :-1], shap[0, -1]
names = model.feature_names_
log_odds = np.log(model.predict_proba(sample)[:, 1] / model.predict_proba(sample)[:, 0])
print(f"rows sum to the log-odds: {np.allclose(contributions.sum(axis=1) + base, log_odds)}")

# %%
# Three views of the same values: the mean absolute contribution of every
# feature, the contribution of age against age (one dot per person), and the
# explanation of one person's prediction.
importance = np.abs(contributions).mean(axis=0)
order = np.argsort(importance)
age = names.tolist().index("age")
person = int(np.argmax(model.predict_proba(sample)[:, 1] > 0.9))
top = np.argsort(np.abs(contributions[person]))[-8:]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
axes[0].barh(names[order], importance[order], color="#257de0")
axes[0].set(title="Mean |SHAP| (log-odds)", xlabel="mean absolute contribution")
axes[1].scatter(sample["age"], contributions[:, age], s=4, alpha=0.4, color="#257de0")
axes[1].axhline(0, color="#999999", lw=0.8)
axes[1].set(title="Effect of age", xlabel="age", ylabel="SHAP value of age (log-odds)")
colors = ["#b8292a" if v > 0 else "#1757ac" for v in contributions[person, top]]
labels = [f"{names[i]} = {sample.iloc[person, i]}" for i in top]
axes[2].barh(labels, contributions[person, top], color=colors)
axes[2].axvline(0, color="#999999", lw=0.8)
p = model.predict_proba(sample.iloc[[person]])[0, 1]
axes[2].set(title=f"One person: P(>50k) = {p:.2f}", xlabel="contribution (log-odds)")
plt.show()

# %%
# Marital status and age lead, then relationship, capital gains and
# education. Age lowers the odds sharply below 25 and raises them most between
# 45 and 55, a little less after; the vertical spread at a given age is its
# interaction with the other features.
